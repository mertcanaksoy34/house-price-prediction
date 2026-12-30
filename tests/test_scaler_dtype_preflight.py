from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.environment_preflight import compare_arrays
from src.optimization import write_json
from src.scaler_dtype_preflight import (
    ACCEPTANCE_REPORT,
    TRAINING_COUNTS,
    compare_feature_snapshots,
    proposal_fingerprint,
    require_acceptance,
    run_candidate_replay,
    sample_count_matches,
)


class ScalerDtypePreflightTests(unittest.TestCase):
    def test_equal_int64_float64_scalar_is_accepted(self):
        self.assertTrue(sample_count_matches(np.array(27707, dtype="int64"),
                                             np.array(27707.0, dtype="float64"), 27707))

    def test_different_counts_are_rejected(self):
        self.assertFalse(sample_count_matches(np.array(27707, dtype="int64"),
                                              np.array(27708.0, dtype="float64"), 27707))

    def test_fractional_sample_count_is_rejected_without_rounding(self):
        self.assertFalse(sample_count_matches(np.array(27707, dtype="int64"),
                                              np.array(27707.000000000004, dtype="float64"), 27707))

    def test_wrong_scalar_shape_is_rejected(self):
        self.assertFalse(sample_count_matches(np.array([27707], dtype="int64"),
                                              np.array([27707.0], dtype="float64"), 27707))

    def test_nan_infinity_boolean_and_other_dtypes_are_rejected(self):
        for value in (np.array(np.nan), np.array(np.inf), np.array(-np.inf), np.array(True),
                      np.array(27707, dtype="int64"), np.array(27707.0, dtype="float32")):
            with self.subTest(value=value):
                self.assertFalse(sample_count_matches(np.array(27707, dtype="int64"), value, 27707))
        self.assertFalse(sample_count_matches(np.array(True), np.array(1.0), 1))

    def test_expected_training_count_must_match(self):
        self.assertFalse(sample_count_matches(np.array(27707, dtype="int64"),
                                              np.array(27707.0, dtype="float64"), 27708))

    def test_exact_positive_integer_range_is_required(self):
        for count in (0, -1, 2**53 + 1):
            with self.subTest(count=count):
                self.assertFalse(sample_count_matches(np.array(count, dtype="int64"),
                                                      np.array(count, dtype="float64"), count))
        self.assertTrue(sample_count_matches(np.array(2**53, dtype="int64"),
                                             np.array(2**53, dtype="float64"), 2**53))

    def test_only_the_five_allowlisted_fields_can_have_different_dtypes(self):
        features = {f"array_{i}": np.array([i], dtype="int64") for i in range(146)}
        features["prepared_numeric"] = np.ones((2, 3), dtype="float64")
        historical = {**features, **{field: np.array(n, dtype="int64") for field, n in TRAINING_COUNTS.items()}}
        proposed = {**features, **{field: np.array(n, dtype="float64") for field, n in TRAINING_COUNTS.items()}}
        with tempfile.TemporaryDirectory() as temporary:
            old, new = (Path(temporary) / name for name in ("old.npz", "new.npz"))
            np.savez(old, **historical)
            np.savez(new, **proposed)
            self.assertFalse(compare_arrays(old, new)["passed"])
            comparison = compare_feature_snapshots(old, new, TRAINING_COUNTS, 2)
            self.assertTrue(comparison["passed"])
            self.assertEqual(comparison["original_strict_comparison"]["exactly_equal_arrays"], 147)
            self.assertEqual(len(comparison["dtype_exceptions"]), 5)

            proposed["array_0"] = proposed["array_0"].astype("float64")
            np.savez(new, **proposed)
            comparison = compare_feature_snapshots(old, new, TRAINING_COUNTS, 2)
            self.assertFalse(comparison["passed"])
            self.assertEqual([item["field"] for item in comparison["unexpected_differences"]], ["array_0"])

    def test_failed_gate_stops_before_loading_baseline_or_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            context = {"manifest_sha256": "synthetic"}
            receipt = {"context": context, "passed": False}
            write_json(work / ACCEPTANCE_REPORT, {**receipt, "acceptance_fingerprint_sha256": proposal_fingerprint(receipt)})
            with patch("src.scaler_dtype_preflight.verify_baseline") as baseline, \
                    patch("src.scaler_dtype_preflight.replay_models") as replay:
                with self.assertRaisesRegex(ValueError, "passing preprocessing receipt"):
                    run_candidate_replay(work, context, None, None, None, {}, {}, {}, {}, {})
                baseline.assert_not_called()
                replay.assert_not_called()

    def test_acceptance_is_bound_to_the_verified_context(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            context = {"manifest_sha256": "original", "snapshot_sha256": "original-arrays"}
            receipt = {"context": context, "passed": True}
            write_json(work / ACCEPTANCE_REPORT, {**receipt, "acceptance_fingerprint_sha256": proposal_fingerprint(receipt)})
            self.assertTrue(require_acceptance(work, context)["passed"])
            with self.assertRaisesRegex(ValueError, "these frozen inputs"):
                require_acceptance(work, {**context, "snapshot_sha256": "different-arrays"})
