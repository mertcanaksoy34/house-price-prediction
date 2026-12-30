import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import frozen_split_manifest as manifest
from src.benchmark import validate_modeling_input
from src.data import SOURCE_INDEX
from src.preprocessing import FEATURE_COLUMNS
from src.split import build_split


class FrozenSplitManifestTests(unittest.TestCase):
    def setUp(self):
        self.dataset = "a" * 64
        self.groups = pd.Series([f"{value:064x}" for value in range(15) for _ in range(2)], dtype="string")
        self.split = build_split(self.groups, self.dataset)
        self.payload = manifest.manifest_payload(self.groups, self.split, self.dataset)
        self.document = json.loads(self.payload)

    def parse(self, document=None, **kwargs):
        payload = self.payload if document is None else json.dumps(document).encode("utf-8")
        return manifest.parse_manifest(payload, kwargs.get("groups", self.groups),
                                       dataset_sha256=kwargs.get("dataset", self.dataset),
                                       expected_split_id=kwargs.get("split", self.split.split_id))

    def test_round_trip_fingerprint_and_exact_assignments(self):
        protocol = self.document["protocol"]
        switches = self.split.assignment
        self.assertEqual(protocol["holdout_groups"], sorted(self.groups[switches["partition"].eq("holdout")].unique()))
        canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.assertEqual(self.split.split_id, "group-holdout-v1-" + hashlib.sha256(canonical).hexdigest())
        parsed = self.parse()
        self.assertEqual(parsed.split_id, self.split.split_id)
        pd.testing.assert_frame_equal(parsed.assignment, switches)

    def test_row_order_invariance(self):
        shuffled = self.groups.sample(frac=1, random_state=4)
        parsed = self.parse(groups=shuffled)
        pd.testing.assert_frame_equal(parsed.assignment, self.split.assignment.loc[shuffled.index])

    def test_wrong_data_or_trusted_split_fingerprint(self):
        with self.assertRaisesRegex(ValueError, "data_sha256"):
            self.parse(dataset="b" * 64)
        with self.assertRaisesRegex(ValueError, "approved split ID"):
            self.parse(split="group-holdout-v1-" + "0" * 64)

    def test_rejects_tampered_folds_even_when_support_does_not_change(self):
        folds = self.document["protocol"]["development_folds"]
        other = next(entry for entry in folds if entry[1] != folds[0][1])
        folds[0][1], other[1] = other[1], folds[0][1]
        with self.assertRaisesRegex(ValueError, "protocol fingerprint"):
            self.parse(self.document)
        self.document["split_id"] = manifest.protocol_fingerprint(self.document["protocol"])
        with self.assertRaisesRegex(ValueError, "approved split ID"):
            self.parse(self.document)

    def test_rejects_wrong_protocol_metadata(self):
        for key, value in (("group_version", "wrong"), ("split_version", "wrong"), ("seed", True),
                           ("holdout_fraction", "0.2")):
            with self.subTest(key=key):
                document = json.loads(self.payload)
                document["protocol"][key] = value
                with self.assertRaisesRegex(ValueError, key):
                    self.parse(document)

    def test_rejects_missing_unknown_duplicate_and_overlapping_groups(self):
        for expected in ("Missing", "Unknown", "Duplicate", "holdout group also"):
            with self.subTest(expected=expected):
                document = json.loads(self.payload)
                protocol = document["protocol"]
                holdout = protocol["holdout_groups"]
                if expected == "Missing":
                    holdout.pop()
                elif expected == "Unknown":
                    holdout.append("f" * 64)
                elif expected == "Duplicate":
                    holdout.append(holdout[0])
                else:
                    protocol["development_folds"].append([holdout[0], 1])
                with self.assertRaisesRegex(ValueError, expected):
                    self.parse(document)

    def test_rejects_duplicate_json_keys_even_when_values_match(self):
        payload = self.payload.replace(b'"schema_version": 1', b'"schema_version": 1, "schema_version": 1')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            manifest.parse_manifest(payload, self.groups, dataset_sha256=self.dataset,
                                    expected_split_id=self.split.split_id)

    def test_rejects_invalid_fold_numbers_boolean_and_holdout_fold_fields(self):
        for invalid in (0, 6, True, 1.0, "1", None):
            with self.subTest(invalid=invalid):
                self.document["protocol"]["development_folds"][0][1] = invalid
                with self.assertRaisesRegex(ValueError, "Invalid development fold"):
                    self.parse(self.document)
        self.document = json.loads(self.payload)
        self.document["protocol"]["holdout_folds"] = [[self.groups.iloc[0], 1]]
        with self.assertRaisesRegex(ValueError, "Invalid split protocol schema"):
            self.parse(self.document)

    def test_rejects_bad_schema_and_non_original_group_order(self):
        with self.assertRaises(ValueError):
            manifest.parse_manifest(b"{broken", self.groups, dataset_sha256=self.dataset,
                                    expected_split_id=self.split.split_id)
        self.document["protocol"]["holdout_groups"].reverse()
        with self.assertRaisesRegex(ValueError, "group ordering"):
            self.parse(self.document)

    def test_missing_manifest_stops_before_data_load_or_split_fallback(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(manifest, "LOCAL_STORAGE", Path(directory)):
            with patch.object(manifest, "load_house_data") as load, patch.object(manifest, "build_split") as split:
                with self.assertRaises(FileNotFoundError):
                    manifest.load_frozen_development(Path("unused"), Path(directory) / "absent.json")
                load.assert_not_called()
                split.assert_not_called()

    def test_historical_row_verification_checks_positions_export_indexes_and_folds(self):
        frame = pd.DataFrame({SOURCE_INDEX: np.arange(10, 10 + len(self.groups)), "group_id": self.groups})
        assignment = self.split.assignment
        with tempfile.TemporaryDirectory() as directory, patch.object(manifest, "LOCAL_STORAGE", Path(directory)):
            snapshot = Path(directory) / "rows.npz"
            np.savez_compressed(snapshot, export_index=frame[SOURCE_INDEX].to_numpy(),
                                groups=self.groups.to_numpy(dtype=str),
                                development=assignment["partition"].eq("development").to_numpy(),
                                fold=assignment["cv_fold"].fillna(0).to_numpy(dtype=np.int8))
            self.assertEqual(manifest.verify_historical_rows(frame, self.split, snapshot)["rows_matched"], len(frame))
            with self.assertRaisesRegex(ValueError, "row positions"):
                manifest.verify_historical_rows(frame.iloc[::-1], self.split, snapshot)
            with self.assertRaisesRegex(ValueError, "export_index"):
                manifest.verify_historical_rows(frame.assign(**{SOURCE_INDEX: frame[SOURCE_INDEX].iloc[::-1].to_numpy()}),
                                                self.split, snapshot)
            with self.assertRaisesRegex(ValueError, "not unique"):
                manifest.verify_historical_rows(frame.assign(**{SOURCE_INDEX: 0}), self.split, snapshot)

    def test_development_contract_excludes_holdout_before_target_transform(self):
        split = self.parse()
        dev = split.assignment["partition"].eq("development")
        frame = pd.DataFrame([("House", "City", "Location", 5, 0, 1)] * len(self.groups), columns=FEATURE_COLUMNS)
        frame["group_id"] = self.groups
        frame["price"] = np.where(dev, 100, -1)
        partition_sizes = {"development": (int(dev.sum()), self.groups[dev].nunique()),
                           "holdout": (int((~dev).sum()), self.groups[~dev].nunique())}
        fold_sizes = [(int(valid.sum()), self.groups[valid].nunique())
                      for valid in (split.assignment["cv_fold"].eq(k).fillna(False) for k in range(1, 6))]
        with patch.object(manifest, "EXPECTED_PARTITIONS", partition_sizes), \
                patch.object(manifest, "EXPECTED_VALIDATION_SIZES", fold_sizes):
            data = manifest._development(frame, split, self.dataset, include_modeling=True)
            validate_modeling_input(data)
            pd.testing.assert_index_equal(data.features.index, frame.index[dev])
            self.assertTrue(data.target.eq(100).all())
            self.assertFalse(set(data.groups) & set(self.groups[~dev]))
            features_only = manifest._development(frame, split, self.dataset, include_modeling=False)
            self.assertIsNone(features_only.target)
            self.assertIsNone(features_only.groups)

    def test_historical_frozen_source_hashes_are_preserved(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "config/final_candidate.json"
        payload = path.read_bytes()
        self.assertEqual(hashlib.sha256(payload).hexdigest(),
                         "b1cda2f74371062196f375a84532aa84d37ed747346a6d0a34b2d47af371829b")
        for filename, digest in json.loads(payload)["source_sha256"].items():
            self.assertEqual(hashlib.sha256((root / filename).read_bytes()).hexdigest(), digest)
