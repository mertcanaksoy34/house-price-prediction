from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from src.environment_preflight import compare_arrays, compare_snapshots, prediction_parity


class EnvironmentPreflightTests(unittest.TestCase):
    def test_prediction_threshold_is_symmetric_and_uses_the_larger_bound(self):
        left = np.array([10., 2_000_000., -100., 20.])
        right = np.array([11., 2_000_002., -101., 21.01])
        tolerance = {"relative": 1e-6, "absolute_price_units": 1.0}
        report = prediction_parity(left, right, tolerance)
        self.assertEqual(report["outside_tolerance"], 1)
        self.assertEqual(report["different_clipping_decision"], 0)
        self.assertEqual(report, prediction_parity(right, left, tolerance))
        self.assertFalse(report["passed"])

    def test_clipping_parity_rejects_sign_changes_even_inside_price_tolerance(self):
        report = prediction_parity(
            np.array([-0.2, 10.]), np.array([0.2, 10.]),
            {"relative": 1e-6, "absolute_price_units": 1.0},
        )
        self.assertEqual(report["outside_tolerance"], 0)
        self.assertEqual(report["different_clipping_decision"], 1)
        self.assertFalse(report["passed"])
        with self.assertRaisesRegex(ValueError, "align and be finite"):
            prediction_parity(np.array([np.inf]), np.array([1.]),
                              {"relative": 1e-6, "absolute_price_units": 1.0})

    def test_split_comparison_checks_assignments_even_when_counts_match(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for environment, assignment in (("old", [1, 2, 0]), ("new", [2, 1, 0])):
                output = root / environment
                output.mkdir()
                (output / "split_summary.json").write_text(
                    json.dumps({"approved_split_matches": True, "development_rows": 2, "holdout_rows": 1}),
                    encoding="utf-8",
                )
                np.savez(output / "local_split_rows.npz", fold=np.asarray(assignment),
                         groups=np.array(["group A", "group B", "group C"]))
            report = root / "parity.json"
            with self.assertRaisesRegex(ValueError, "Split or preprocessing parity failed"):
                compare_snapshots(root / "old", root / "new", report)
            check = json.loads(report.read_text(encoding="utf-8"))
            self.assertFalse(check["split_passed"])
            self.assertEqual(check["full_assignment_parity"]["differences"],
                             [{"field": "fold", "mismatched_values": 2}])

    def test_preprocessing_array_comparison_checks_schema_separately_from_numeric_tolerance(self):
        with TemporaryDirectory() as directory:
            old, new = (Path(directory) / name for name in ("old.npz", "new.npz"))
            np.savez(old, names=np.array(["area", "city"]), data=np.array([1., 2.]))
            np.savez(new, names=np.array(["city", "area"]), data=np.array([1., 2. + 1e-14]))
            report = compare_arrays(old, new, atol=1e-12, rtol=1e-12)
            self.assertFalse(report["passed"])
            self.assertEqual(report["differences"], [{"field": "names", "mismatched_values": 2}])
            self.assertGreater(report["max_absolute_numeric_difference"], 0)


if __name__ == "__main__":
    unittest.main()
