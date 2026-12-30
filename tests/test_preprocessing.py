from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import isspmatrix_csr
from sklearn.base import clone

from src.data import LoadedData, SalesData, make_group_ids
from src.preprocessing import (
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_preprocessor,
    inverse_target,
    prepare_features,
    select_features,
    transform_target,
)
from src import preprocessing_validation as validation
from src.split import build_split


def properties():
    return pd.DataFrame([
        ("  HOUSE ", "North City", "  Central   Park ", Decimal("5.0"), 2, 3),
        ("Flat", "South City", "Central Park", Decimal("10"), 0, 0),
        ("House", "North City", "Lakeside", Decimal("15"), 3, 4),
    ], columns=FEATURE_COLUMNS)


class FeatureContractTests(unittest.TestCase):
    def test_allowlist_excludes_targets_and_all_metadata(self):
        original = properties()
        enriched = original.assign(price=99, price_log=1, price_per_marla=12, purpose="For Sale",
                                   group_id="group", partition="development", cv_fold=1, extra=42,
                                   **{"Unnamed: 0": 8})
        pd.testing.assert_frame_equal(select_features(enriched), original)
        self.assertEqual(list(prepare_features(original).columns),
                         ["property_type", "city", "city_location", *NUMERIC_FEATURES])
        with self.assertRaisesRegex(ValueError, "unexpected columns"):
            build_preprocessor().fit(enriched)

    def test_invalid_schema_and_duplicate_columns(self):
        valid = properties()
        with self.assertRaisesRegex(TypeError, "DataFrame"):
            prepare_features(valid.to_dict("records"))
        with self.assertRaisesRegex(ValueError, "Missing required property fields: location"):
            prepare_features(valid.drop(columns="location"))
        with self.assertRaisesRegex(ValueError, "duplicate column names"):
            prepare_features(pd.concat([valid, valid["city"]], axis=1))
        with self.assertRaisesRegex(ValueError, "at least one row"):
            prepare_features(valid.iloc[:0])

    def test_invalid_categories(self):
        for column in ("property_type", "city", "location"):
            for value in (" \t ", None, pd.NA, 12):
                with self.subTest(column=column, value=value):
                    with self.assertRaisesRegex(ValueError, f"{column} must be a nonblank string"):
                        prepare_features(properties().assign(**{column: value}))

    def test_normalization_matches_group_profile_and_does_not_mutate_inputs(self):
        original = properties()
        snapshot = original.copy(deep=True)
        alternative = original.copy()
        alternative.loc[0, ["city", "location", "property_type"]] = [
            " north\tCITY ", "CENTRAL\u00a0PARK", "house"
        ]
        alternative.loc[0, "Area_in_Marla"] = Decimal("5.00")
        self.assertTrue(make_group_ids(original).equals(make_group_ids(alternative)))
        pd.testing.assert_frame_equal(prepare_features(original), prepare_features(alternative))
        self.assertEqual(prepare_features(original).iloc[0]["city_location"], '["north city","central park"]')
        pd.testing.assert_frame_equal(original, snapshot)

    def test_city_location_pairs_are_collision_safe(self):
        frame = properties()
        frame.loc[0, ["city", "location"]] = ["a|b", "c"]
        frame.loc[1, ["city", "location"]] = ["a", "b|c"]
        self.assertEqual(frame.iloc[0]["city"] + "|" + frame.iloc[0]["location"],
                         frame.iloc[1]["city"] + "|" + frame.iloc[1]["location"])
        self.assertEqual(prepare_features(frame)["city_location"].nunique(), len(frame))
        self.assertNotEqual(prepare_features(properties()).iloc[0]["city_location"],
                            prepare_features(properties()).iloc[1]["city_location"])

    def test_area_overflow_underflow_and_invalid_values(self):
        cases = [
            (Decimal("1e999"), "overflows float64"), (10**400, "overflows float64"),
            (Decimal("1e-999"), "underflows to zero"), (Decimal("1e40"), "is outside the supported float32"),
            (Decimal("1e-40"), "is outside the supported float32"), (0, "must be positive"),
            (-1, "must be positive"), (float("nan"), "must be finite"),
            (float("inf"), "must be finite"), (float("-inf"), "must be finite"),
            (Decimal("NaN"), "must be finite"), (Decimal("sNaN"), "must be finite"),
            (Decimal("-Infinity"), "must be finite"), ("5", "must be a real number"),
            (True, "must be a real number"), (None, "must be a real number"),
        ]
        for value, reason in cases:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, f"Area_in_Marla {reason}"):
                prepare_features(properties().assign(Area_in_Marla=value))

    def test_room_counts_are_exact_and_nonnegative(self):
        cases = [
            (-1, "non-negative integer"), (2.5, "non-negative integer"),
            (Decimal("2.00000000000000001"), "non-negative integer"),
            (2**24 + 1, "supported exact integer range"), (None, "must be a real number"),
            (np.bool_(False), "must be a real number"), (float("inf"), "must be finite"),
            (float("nan"), "must be finite"),
        ]
        for column in ("baths", "bedrooms"):
            for value, reason in cases:
                with self.subTest(column=column, value=value):
                    with self.assertRaisesRegex(ValueError, f"{column} .*{reason}"):
                        prepare_features(properties().assign(**{column: value}))
        ready = prepare_features(properties())
        self.assertEqual(ready.loc[1, ["baths", "bedrooms"]].tolist(), [0, 0])
        self.assertEqual(ready[list(NUMERIC_FEATURES)].dtypes.astype(str).tolist(),
                         ["float64", "int64", "int64"])


class PipelineTests(unittest.TestCase):
    def test_training_vocabulary_and_scaler_exclude_validation(self):
        train = properties()
        validation_features = train.iloc[[0]].assign(property_type="farm", location="Coast", Area_in_Marla=999)
        pipeline = build_preprocessor(scale_numeric=True).fit(train)
        names_before = pipeline.get_feature_names_out().tolist()
        matrix = pipeline.transform(validation_features)
        self.assertEqual(matrix.shape, (1, len(names_before)))
        columns = pipeline.named_steps["columns"].named_transformers_
        encoder = columns["categorical"]
        self.assertEqual(encoder.categories_[0].tolist(), ["flat", "house"])
        self.assertNotIn('["north city","coast"]', encoder.categories_[2])
        scaler = columns["numeric"]
        numeric = prepare_features(train).loc[:, list(NUMERIC_FEATURES)].to_numpy()
        np.testing.assert_allclose(scaler.mean_, numeric.mean(axis=0))
        np.testing.assert_allclose(scaler.var_, numeric.var(axis=0))
        self.assertEqual(scaler.n_samples_seen_, len(train))
        self.assertEqual(names_before, pipeline.get_feature_names_out().tolist())
        self.assertIn("categorical__city=north city", names_before)
        self.assertEqual(matrix[0, names_before.index("categorical__city=north city")], 1)
        self.assertEqual(matrix[:, 3:].nnz, 1)

        unknown = validation_features.assign(city="unseen")
        self.assertEqual(pipeline.transform(unknown)[:, 3:].nnz, 0)
        self.assertTrue(np.isfinite(pipeline.transform(unknown).data).all())

    def test_shapes_order_sparse_and_single_row_inference(self):
        train = properties()
        reversed_columns = list(reversed(FEATURE_COLUMNS))
        for scale in (False, True):
            with self.subTest(scale=scale):
                first = build_preprocessor(scale_numeric=scale).fit(train)
                second = clone(first).fit(train.iloc[::-1][reversed_columns])
                names = first.get_feature_names_out().tolist()
                self.assertEqual(names, second.get_feature_names_out().tolist())
                self.assertEqual(len(names), len(set(names)))
                batch = first.transform(train[reversed_columns])
                single = first.transform(train.iloc[[1]])
                self.assertTrue(isspmatrix_csr(batch))
                self.assertTrue(isspmatrix_csr(single))
                self.assertEqual(batch.shape[1], single.shape[1])
                np.testing.assert_allclose(batch.getrow(1).toarray(), single.toarray())
                np.testing.assert_allclose(batch.toarray(), second.transform(train).toarray())
                if not scale:
                    np.testing.assert_allclose(batch[:, :3].toarray(),
                                               prepare_features(train)[list(NUMERIC_FEATURES)].to_numpy())

    def test_constant_schema_still_returns_sparse_output(self):
        row = properties().iloc[[0]]
        matrix = build_preprocessor().fit_transform(row)
        self.assertTrue(isspmatrix_csr(matrix))
        self.assertEqual(matrix.shape, (1, 6))

    def test_validation_target_changes_do_not_change_fitted_state(self):
        frame = properties().assign(price=[100, 200, 300], partition="development")

        def fit_with_validation(data):
            pipeline = build_preprocessor(scale_numeric=True).fit(select_features(data.iloc[:2]))
            transformed = pipeline.transform(select_features(data.iloc[2:]))
            return pipeline, transformed

        first, matrix = fit_with_validation(frame)
        changed = frame.copy()
        changed.loc[2, "price"] = 9_000_000
        other, alternative = fit_with_validation(changed)
        first_columns = first.named_steps["columns"].named_transformers_
        other_columns = other.named_steps["columns"].named_transformers_
        for actual, expected in zip(first_columns["categorical"].categories_,
                                    other_columns["categorical"].categories_, strict=True):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(first_columns["numeric"].mean_, other_columns["numeric"].mean_)
        np.testing.assert_array_equal(first_columns["numeric"].var_, other_columns["numeric"].var_)
        np.testing.assert_array_equal(matrix.toarray(), alternative.toarray())


class ApprovedDevelopmentTests(unittest.TestCase):
    def test_wrong_fingerprint_is_rejected_before_split(self):
        with TemporaryDirectory() as directory:
            csv_path = Path(directory) / "synthetic.csv"
            csv_path.write_text(",property_type,price,location,city,baths,purpose,bedrooms,Area_in_Marla\n"
                                "0,House,100,Park,Example City,1,For Sale,2,3\n", encoding="utf-8")
            with patch.object(validation, "build_split") as split:
                with self.assertRaisesRegex(ValueError, "Dataset SHA-256 mismatch"):
                    validation.load_verified_development(csv_path)
                split.assert_not_called()

    def test_wrong_split_is_rejected_before_features_are_selected(self):
        loaded = LoadedData(pd.DataFrame(), validation.EXPECTED_DATA_SHA256, 0)
        prepared = SalesData(pd.DataFrame({"group_id": [f"group-{i}" for i in range(10)]}),
                             validation.EXPECTED_SCOPE_COUNTS, {})
        with patch.object(validation, "load_house_data", return_value=loaded), \
             patch.object(validation, "prepare_sales", return_value=prepared), \
             patch.object(validation, "select_features") as select:
            with self.assertRaisesRegex(ValueError, "Split ID mismatch"):
                validation.load_verified_development("synthetic.csv")
            select.assert_not_called()

    def test_holdout_is_excluded_before_any_projection_fit_or_transform(self):
        frame = properties().iloc[[0] * 15].reset_index(drop=True)
        frame["group_id"] = [f"group-{i:02}" for i in range(len(frame))]
        data_hash = "a" * 64
        split = build_split(frame["group_id"], data_hash)
        is_holdout = split.assignment["partition"].eq("holdout")
        frame.loc[is_holdout, "Area_in_Marla"] = Decimal("1e999")
        frame.loc[is_holdout, "property_type"] = None
        dev_folds = split.assignment.loc[~is_holdout, "cv_fold"]
        sizes = tuple((int(dev_folds.eq(i).sum()), int(dev_folds.eq(i).sum())) for i in range(1, 6))
        partitions = {"development": (12, 12), "holdout": (3, 3)}
        with patch.multiple(validation, EXPECTED_DATA_SHA256=data_hash, EXPECTED_SPLIT_ID=split.split_id,
                            EXPECTED_SCOPE_COUNTS={}, EXPECTED_PARTITIONS=partitions,
                            EXPECTED_VALIDATION_SIZES=sizes), \
             patch.object(validation, "load_house_data", return_value=LoadedData(frame, data_hash, 0)), \
             patch.object(validation, "prepare_sales", return_value=SalesData(frame, {}, {})):
            development = validation.load_verified_development("synthetic.csv")
            self.assertTrue(development.features.index.equals(frame.index[~is_holdout]))
            results = validation.validate_preprocessing_folds(development)
        self.assertEqual(len(results), 5)
        self.assertTrue(all(result["csr_finite"] for result in results))


class TargetTests(unittest.TestCase):
    def test_target_round_trip_on_both_scales(self):
        prices = [Decimal("0.0001"), Decimal("20000"), Decimal("44900000")]
        for log in (False, True):
            with self.subTest(log=log):
                raw = inverse_target(transform_target(prices, log=log), log=log)
                np.testing.assert_allclose(raw, [0.0001, 20000, 44900000], rtol=1e-12, atol=0)

    def test_target_rejects_invalid_or_overflowing_values(self):
        with self.assertRaisesRegex(ValueError, "Observed price must be positive"):
            transform_target([0], log=True)
        with self.assertRaisesRegex(ValueError, "must be finite"):
            transform_target([float("nan")])
        with self.assertRaisesRegex(ValueError, "overflows float64"):
            inverse_target([1000], log=True)
        np.testing.assert_array_equal(inverse_target([-1, 0, 1]), [-1, 0, 1])


if __name__ == "__main__":
    unittest.main()
