import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.benchmark import fit_geographic_medians, predict_geographic_medians
from src.data import SOURCE_INDEX
from src.final_holdout import (
    MODEL_FILE, MODEL_IDS, claim_run, evaluate_once, evaluate_predictions,
    freeze_predictions, holdout_segments, read_frozen_predictions,
)
from src.preprocessing import CATEGORICAL_FEATURES, FEATURE_COLUMNS, prepare_features


BANDS = {
    "price_band_upper_edges": [5_000_000, 10_000_000, 20_000_000, 30_000_000],
    "area_band_upper_edges": [3, 5, 10, 20],
    "large_profile_min_rows": 5,
}
LEVELS = [["city_location", "property_type"], ["city", "property_type"], ["property_type"], []]


class FinalHoldoutTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.Index([3, 8, 11])
        self.export = pd.Series([41, 18, 63], index=self.index)
        self.predicted = pd.DataFrame({key: [12., 10., -2.] for key in MODEL_IDS}, index=self.index)
        self.target = pd.Series([10., 10., 12.], index=self.index)
        self.metadata = pd.DataFrame({"group_id": ["g1", "g1", "g2"], "city": ["a", "a", "b"]}, index=self.index)

    def test_frozen_predictions_are_finite_and_aligned_by_both_indexes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "predictions.npz"
            receipt = freeze_predictions(path, self.export, self.predicted)
            pd.testing.assert_frame_equal(read_frozen_predictions(path, receipt, self.export), self.predicted)
            for wrong in (self.export[::-1], self.export + 1):
                with self.assertRaisesRegex(ValueError, "no longer align"):
                    read_frozen_predictions(path, receipt, wrong)
            with self.assertRaises(FileExistsError):
                freeze_predictions(path, self.export, self.predicted)
            with self.assertRaises(ValueError):
                freeze_predictions(Path(temp) / "bad.npz", self.export, self.predicted.assign(catboost=np.nan))
            with path.open("ab") as stream:
                stream.write(b"modified")
            with self.assertRaisesRegex(ValueError, "fingerprint changed"):
                read_frozen_predictions(path, receipt, self.export)

    def test_target_index_must_match_predictions_exactly(self):
        with self.assertRaisesRegex(ValueError, "same row order"):
            evaluate_predictions(self.target[::-1], self.predicted, self.metadata)

    def test_metrics_clip_negative_values_and_preserve_signed_error_direction(self):
        pooled, segments = evaluate_predictions(self.target, self.predicted, self.metadata)
        result = pooled["catboost"]
        self.assertEqual(result["negative_count"], 1)
        self.assertAlmostEqual(result["mae"], 14 / 3)
        self.assertAlmostEqual(result["mae_before_clip"], 16 / 3)
        self.assertAlmostEqual(result["rmse"], np.sqrt(148 / 3))
        self.assertAlmostEqual(result["median_signed_error"], 0)
        self.assertEqual(result["median_absolute_error"], 2)
        self.assertEqual(result["underprediction_rate"], 1 / 3)
        self.assertTrue(all(row["r2"] is None for row in segments))
        self.assertEqual([(row["rows"], row["groups"]) for row in segments if row["model"] == "catboost"], [(2, 1), (1, 1)])

    def test_geographic_fallback_needs_five_distinct_development_groups(self):
        x = pd.DataFrame({"city_location": ["a1"] * 6 + ["a2"] * 5, "city": ["a"] * 11,
                          "property_type": ["house"] * 11})
        y = pd.Series([10.] * 6 + [100.] * 5)
        groups = pd.Series(["g1"] * 6 + ["g2", "g3", "g4", "g5", "g6"])
        tables, fallback = fit_geographic_medians(x, y, groups, min_training_groups=5, levels=LEVELS)
        index = pd.DataFrame([("a1", "a", "house"), ("a2", "a", "house"), ("c1", "c", "flat")], columns=x.columns)
        predictions, usage = predict_geographic_medians(index, tables, fallback)
        np.testing.assert_array_equal(predictions, [10, 100, 10])
        self.assertEqual([row["rows"] for row in usage], [1, 1, 0, 1])

    def test_frozen_segments_use_all_development_locations_and_holdout_group_sizes(self):
        x = pd.DataFrame([("House", "City", "Center", 5, 1, 2), ("Flat", "City", "Other", 10, 1, 2),
                          ("Flat", "City", "Other", 10, 1, 2)], columns=FEATURE_COLUMNS, index=self.index)
        train = prepare_features(x.iloc[[0]])
        groups = pd.Series(["a", "b", "b"], index=self.index)
        target = pd.Series([5_000_000, 5_000_001, 30_000_001], index=self.index)
        rows = holdout_segments(prepare_features(x), train, target, groups, BANDS)
        self.assertEqual(rows["city_location_seen"].tolist(), ["seen", "unseen", "unseen"])
        self.assertEqual(rows["profile_size"].tolist(), ["1 row", "2–4 rows", "2–4 rows"])
        self.assertEqual(rows["price_band"].iloc[0].right, 5_000_000)
        self.assertEqual(rows["price_band"].iloc[1].left, 5_000_000)
        self.assertEqual(rows["area_band"].iloc[0].right, 5)

    def test_failed_or_unfinished_attempt_cannot_be_reclaimed(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            record = claim_run(directory, {"synthetic": True})
            with self.assertRaises(FileExistsError):
                claim_run(directory, {"second_attempt": True})
            self.assertEqual(json.loads((directory / "run_claim.json").read_bytes()), record)

    def test_one_synthetic_holdout_run_serializes_and_freezes_before_scoring(self):
        rows = [("House", "City", "Center", float(i + 3), 1, 2) for i in range(10)]
        frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
        frame["price"] = np.arange(1, 11) * 100.0
        frame["group_id"] = [f"group-{i}" for i in range(len(frame))]
        frame[SOURCE_INDEX] = np.arange(101, 111)
        is_holdout = pd.Series(frame.index >= 7)
        protocol = {"candidate_sha256": "synthetic", "environment_fingerprint": "synthetic",
                    "split_id": "synthetic", "baseline_ids": ["E01", "E02"]}
        model = {"candidate_id": "synthetic", "effective_hyperparameters": {
            "iterations": 3, "depth": 2, "random_seed": 42, "thread_count": 1, "allow_writing_files": False,
            "verbose": False, "cat_features": list(CATEGORICAL_FEATURES),
        }, "prediction_policy": {"lower_bound": 0}}
        prior = {"experiments": [{"id": "E02", "params": {"levels": LEVELS, "min_training_groups": 5}}],
                 "diagnostics": BANDS, "resources": {"blas_threads": 1}}
        oof = {name: {"mae": 20., "rmse": 25., "r2": 0.2} for name in MODEL_IDS}
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            claim = claim_run(directory, {"synthetic": True})
            evaluate_once(directory, frame, is_holdout, claim, protocol, model, prior, oof, {})
            artifact = json.loads((directory / "artifact_metadata.json").read_bytes())
            self.assertTrue(artifact["serialization"]["exact_prediction_parity"])
            self.assertEqual(artifact["training_rows"], 7)
            self.assertTrue((directory / MODEL_FILE).is_file())
            events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
            self.assertEqual([row["stage"] for row in events],
                             ["fitted_on_development", "all_predictions_frozen", "holdout_targets_released_for_metrics", "completed"])
            self.assertEqual(events[-1]["holdout_evaluation_count"], 1)
