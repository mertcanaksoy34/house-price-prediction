"""Load the verified native CatBoost artifact and predict in reported price units."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

from catboost import CatBoostError, CatBoostRegressor
import pandas as pd

from .preprocessing import (
    CATEGORICAL_FEATURES, FEATURE_COLUMNS, INPUT_CATEGORIES, PREPARED_FEATURES, inverse_target,
    prepare_features,
)


MAX_CATEGORY_LENGTH = 256
PRICE_UNIT = "original_dataset_unit"
PREDICTION_POLICY = {
    "nonfinite": "reject",
    "inverse_log_overflow": "reject",
    "negative_original_scale": "clip_at_zero_and_report",
    "upper_bound": None,
}
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIRECTORY = ROOT / ".phase02-local/phase05b-final"


class ArtifactError(RuntimeError):
    """The configured local artifact is unavailable or violates the trusted contract."""


class PredictionError(RuntimeError):
    """A loaded model failed to produce the required finite predictions."""


@dataclass(frozen=True)
class ArtifactIdentity:
    model_sha256: str
    metadata_sha256: str
    candidate_sha256: str
    candidate_id: str


APPROVED_ARTIFACT = ArtifactIdentity(
    model_sha256="586b3968df2fcd6e3c9fb0adcaee8d5042e18d775a3620c8e78d75f39d56c19e",
    metadata_sha256="5ae5f265b7f3c50003eb1beab8bb14fa712fbf314004e55c83923b2d4d91e348",
    candidate_sha256="b1cda2f74371062196f375a84532aa84d37ed747346a6d0a34b2d47af371829b",
    candidate_id="catboost-optimized",
)


def prepare_inference_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or set(frame.columns) != set(FEATURE_COLUMNS):
        raise ValueError("Expected exactly the six raw property fields.")
    if frame.empty:
        raise ValueError("At least one property record is required.")
    for column in INPUT_CATEGORIES:
        for value in frame[column]:
            if isinstance(value, str):
                if len(value) > MAX_CATEGORY_LENGTH:
                    raise ValueError(f"{column} must be at most {MAX_CATEGORY_LENGTH} characters.")
                try:
                    value.encode("utf-8")
                except UnicodeEncodeError as error:
                    raise ValueError(f"{column} must contain valid Unicode.") from error
    return prepare_features(frame)


@dataclass(frozen=True)
class HousePricePredictor:
    model: CatBoostRegressor
    model_id: str
    threads: int

    def predict_raw_frame(self, frame: pd.DataFrame) -> pd.Series:
        prepared = prepare_inference_frame(frame)
        try:
            raw = inverse_target(self.model.predict(prepared, thread_count=self.threads))
        except (CatBoostError, ValueError, OverflowError) as error:
            raise PredictionError("The model could not produce finite original-scale estimates.") from error
        if raw.shape != (len(prepared),):
            raise PredictionError("The model returned an unexpected number of predictions.")
        return pd.Series(raw, index=frame.index, name="prediction")

    def predict_frame(self, frame: pd.DataFrame) -> pd.Series:
        predictions = self.predict_raw_frame(frame)
        return predictions.clip(lower=0.0)

    def predict_one(self, record: Mapping) -> float:
        if not isinstance(record, Mapping):
            raise ValueError("Expected one property object.")
        return float(self.predict_frame(pd.DataFrame([dict(record)], dtype=object)).iloc[0])


def load_predictor(model_path: Path = ARTIFACT_DIRECTORY / "catboost_trial_11.cbm",
                   metadata_path: Path = ARTIFACT_DIRECTORY / "artifact_metadata.json", *,
                   identity: ArtifactIdentity = APPROVED_ARTIFACT) -> HousePricePredictor:
    """Load only bytes matched against caller-trusted fingerprints and the feature contract."""
    try:
        metadata_bytes = Path(metadata_path).read_bytes()
    except OSError as error:
        raise ArtifactError("Local model metadata is unavailable.") from error
    if sha256(metadata_bytes).hexdigest() != identity.metadata_sha256:
        raise ArtifactError("Local model metadata SHA-256 mismatch.")
    try:
        metadata = json.loads(metadata_bytes)
    except (ValueError, UnicodeError) as error:
        raise ArtifactError("Local model metadata is invalid.") from error
    expected = {
        "format": "cbm", "sha256": identity.model_sha256, "candidate_sha256": identity.candidate_sha256,
        "candidate_id": identity.candidate_id, "catboost_version": version("catboost"),
        "raw_feature_order": list(FEATURE_COLUMNS), "model_feature_order": list(PREPARED_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES), "target_transformation": "original",
        "prediction_policy": PREDICTION_POLICY,
    }
    if not isinstance(metadata, dict) or any(metadata.get(key) != value for key, value in expected.items()):
        raise ArtifactError("Local model metadata does not match the approved inference contract.")
    parameters = metadata.get("effective_hyperparameters")
    threads = parameters.get("thread_count") if isinstance(parameters, dict) else None
    size = metadata.get("bytes")
    if type(threads) is not int or threads <= 0 or type(size) is not int or size <= 0:
        raise ArtifactError("Local model metadata has invalid size or thread settings.")
    try:
        with Path(model_path).open("rb") as stream:
            model_bytes = stream.read(size + 1)
    except OSError as error:
        raise ArtifactError("Local native model is unavailable.") from error
    if len(model_bytes) != size or sha256(model_bytes).hexdigest() != identity.model_sha256:
        raise ArtifactError("Local native model SHA-256 or size mismatch.")
    try:
        model = CatBoostRegressor().load_model(blob=model_bytes, format="cbm")
    except (CatBoostError, ValueError) as error:
        raise ArtifactError("Verified bytes could not be loaded as a native CatBoost model.") from error
    expected_indices = [PREPARED_FEATURES.index(column) for column in CATEGORICAL_FEATURES]
    if tuple(model.feature_names_) != PREPARED_FEATURES or model.get_cat_feature_indices() != expected_indices:
        raise ArtifactError("Native model feature order or categorical indices do not match.")
    return HousePricePredictor(model, identity.candidate_id, threads)
