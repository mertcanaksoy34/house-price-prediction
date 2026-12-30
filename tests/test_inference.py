from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd

from src.inference import (
    MAX_CATEGORY_LENGTH, PREDICTION_POLICY, ArtifactError, ArtifactIdentity, HousePricePredictor,
    PredictionError, load_predictor, prepare_inference_frame,
)
from src.preprocessing import CATEGORICAL_FEATURES, FEATURE_COLUMNS, PREPARED_FEATURES, prepare_features


PROPERTY = {
    "property_type": "  House ", "city": "Example City", "location": "Example Location",
    "Area_in_Marla": 5, "baths": 2, "bedrooms": 3,
}


def synthetic_artifact(directory: Path):
    """Fit a small artificial fixture with no connection to the approved artifact."""
    features = pd.DataFrame([
        {**PROPERTY, "Area_in_Marla": 3},
        {**PROPERTY, "Area_in_Marla": 10},
        {**PROPERTY, "city": "Different City", "bedrooms": 5},
        {**PROPERTY, "city": "Different City", "baths": 0},
    ])
    model = CatBoostRegressor(iterations=3, depth=2, thread_count=1, random_seed=42,
                              cat_features=list(CATEGORICAL_FEATURES), verbose=False, allow_writing_files=False)
    model.fit(prepare_features(features), [5, 10, 15, 20])
    path = directory / "fixture.cbm"
    model.save_model(path)
    metadata = directory / "fixture.json"
    values = {
        "format": "cbm", "sha256": sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
        "candidate_sha256": "synthetic-test", "candidate_id": "synthetic-test", "catboost_version": version("catboost"),
        "raw_feature_order": list(FEATURE_COLUMNS), "model_feature_order": list(PREPARED_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES), "target_transformation": "original",
        "effective_hyperparameters": {"thread_count": 1}, "prediction_policy": PREDICTION_POLICY,
    }
    metadata.write_text(json.dumps(values), encoding="utf-8")
    identity = ArtifactIdentity(values["sha256"], sha256(metadata.read_bytes()).hexdigest(),
                                values["candidate_sha256"], values["candidate_id"])
    return path, metadata, identity, model


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.path, cls.metadata, cls.identity, cls.original = synthetic_artifact(cls.root)
        cls.predictor = load_predictor(cls.path, cls.metadata, identity=cls.identity)

    def test_native_save_load_and_single_record(self):
        prepared = prepare_features(pd.DataFrame([PROPERTY]))
        expected = self.original.predict(prepared, thread_count=1)[0]
        self.assertEqual(self.predictor.predict_one(PROPERTY), expected)
        self.assertEqual(self.predictor.model_id, "synthetic-test")

    def test_batch_reuses_normalization_and_preserves_row_order(self):
        unknown = {**PROPERTY, "city": "Unknown City", "location": "Unseen Place"}
        features = pd.DataFrame([PROPERTY, unknown], index=[9, 4])
        prepared = prepare_inference_frame(features[features.columns[::-1]])
        pd.testing.assert_frame_equal(prepared, prepare_features(features))
        result = self.predictor.predict_frame(features)
        self.assertEqual(result.index.tolist(), [9, 4])
        self.assertEqual(result.iloc[1], self.predictor.predict_one(unknown))

    def test_invalid_schema_and_numeric_inputs(self):
        invalid = [
            {key: value for key, value in PROPERTY.items() if key != "baths"},
            {**PROPERTY, "price": 1}, {**PROPERTY, "purpose": "For Sale"},
            {**PROPERTY, "city": "  "}, {**PROPERTY, "city": 123},
            {**PROPERTY, "city": "a" * (MAX_CATEGORY_LENGTH + 1)},
            {**PROPERTY, "location": "\ud800"},
            *({**PROPERTY, "Area_in_Marla": value} for value in
              (True, False, "5", 0, -1, np.nan, np.inf, Decimal("1e999"), Decimal("1e-999"), 1e-40)),
            *({**PROPERTY, "baths": value} for value in (True, "2", np.nan, -1, 2.5, 2**24 + 1)),
        ]
        for record in invalid:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    self.predictor.predict_one(record)
        duplicate = pd.DataFrame([PROPERTY]).rename(columns={"bedrooms": "baths"})
        with self.assertRaises(ValueError):
            self.predictor.predict_frame(duplicate)

    def test_raw_policy_clips_only_negative_values_and_rejects_nonfinite(self):
        model = Mock()
        predictor = HousePricePredictor(model, "synthetic-stub", 1)
        frame = pd.DataFrame([PROPERTY, PROPERTY])
        model.predict.return_value = np.array([-12., 1e30])
        np.testing.assert_array_equal(predictor.predict_raw_frame(frame), [-12., 1e30])
        np.testing.assert_array_equal(predictor.predict_frame(frame), [0., 1e30])
        for invalid in (np.inf, -np.inf, np.nan):
            model.predict.return_value = np.array([invalid, 1.])
            with self.assertRaises(PredictionError):
                predictor.predict_frame(frame)

    def test_missing_and_modified_artifacts_fail_closed(self):
        with self.assertRaisesRegex(ArtifactError, "unavailable"):
            load_predictor(self.root / "missing.cbm", self.metadata, identity=self.identity)
        corrupt = self.root / "modified.cbm"
        data = self.path.read_bytes()
        corrupt.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        with self.assertRaisesRegex(ArtifactError, "SHA-256"):
            load_predictor(corrupt, self.metadata, identity=self.identity)
        modified = self.root / "modified.json"
        modified.write_bytes(self.metadata.read_bytes() + b" ")
        with self.assertRaisesRegex(ArtifactError, "metadata SHA-256"):
            load_predictor(self.path, modified, identity=self.identity)

    def test_metadata_with_invalid_feature_contract_is_rejected(self):
        values = json.loads(self.metadata.read_bytes())
        values["model_feature_order"] = values["model_feature_order"][::-1]
        path = self.root / "bad-contract.json"
        path.write_text(json.dumps(values), encoding="utf-8")
        identity = ArtifactIdentity(self.identity.model_sha256, sha256(path.read_bytes()).hexdigest(),
                                    self.identity.candidate_sha256, self.identity.candidate_id)
        with self.assertRaisesRegex(ArtifactError, "inference contract"):
            load_predictor(self.path, path, identity=identity)

    def test_hash_matched_corrupt_or_wrong_native_model_is_rejected(self):
        values = json.loads(self.metadata.read_bytes())
        path = self.root / "invalid.cbm"
        metadata = self.root / "invalid.json"
        for kind in ("corrupt", "wrong feature order"):
            with self.subTest(kind=kind):
                if kind == "corrupt":
                    path.write_bytes(b"test bytes")
                else:
                    model = CatBoostRegressor(iterations=2, thread_count=1, verbose=False, allow_writing_files=False)
                    model.fit(pd.DataFrame({"different": [1, 2, 3]}), [4, 5, 6])
                    model.save_model(path)
                values.update(sha256=sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
                metadata.write_text(json.dumps(values), encoding="utf-8")
                identity = ArtifactIdentity(values["sha256"], sha256(metadata.read_bytes()).hexdigest(),
                                            self.identity.candidate_sha256, self.identity.candidate_id)
                with self.assertRaisesRegex(ArtifactError, "native CatBoost|Native model feature"):
                    load_predictor(path, metadata, identity=identity)
