"""Demonstrate the local inference path with a disposable synthetic model."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from catboost import CatBoostRegressor
import pandas as pd

from .inference import ArtifactIdentity, PREDICTION_POLICY, load_predictor
from .preprocessing import CATEGORICAL_FEATURES, FEATURE_COLUMNS, PREPARED_FEATURES, prepare_features


MODEL_ID = "synthetic-catboost-demo"
PRICE_UNIT = "synthetic_units"
EXAMPLE = {
    "property_type": "House", "city": "Sample City", "location": "Sample District",
    "Area_in_Marla": 5, "baths": 2, "bedrooms": 3,
}


def demo_predictor():
    rows = [
        {**EXAMPLE, "Area_in_Marla": 3, "bedrooms": 2},
        {**EXAMPLE, "Area_in_Marla": 7, "bedrooms": 4},
        {**EXAMPLE, "property_type": "Flat", "Area_in_Marla": 4, "bedrooms": 2},
        {**EXAMPLE, "city": "Another Sample City", "Area_in_Marla": 9},
    ]
    model = CatBoostRegressor(iterations=8, depth=2, random_seed=42, thread_count=1,
                              cat_features=list(CATEGORICAL_FEATURES), verbose=False,
                              allow_writing_files=False)
    model.fit(prepare_features(pd.DataFrame(rows)), [34.0, 82.0, 41.0, 93.0])
    with TemporaryDirectory(prefix="house-price-synthetic-") as directory:
        path = Path(directory) / "synthetic.cbm"
        model.save_model(path)
        model_hash = sha256(path.read_bytes()).hexdigest()
        metadata = {
            "format": "cbm", "sha256": model_hash, "bytes": path.stat().st_size,
            "candidate_sha256": "synthetic-only", "candidate_id": MODEL_ID,
            "catboost_version": version("catboost"), "raw_feature_order": list(FEATURE_COLUMNS),
            "model_feature_order": list(PREPARED_FEATURES), "categorical_features": list(CATEGORICAL_FEATURES),
            "effective_hyperparameters": {"thread_count": 1}, "target_transformation": "original",
            "prediction_policy": PREDICTION_POLICY,
        }
        manifest = Path(directory) / "synthetic_metadata.json"
        payload = json.dumps(metadata).encode("utf-8")
        manifest.write_bytes(payload)
        identity = ArtifactIdentity(model_hash, sha256(payload).hexdigest(), "synthetic-only", MODEL_ID)
        return load_predictor(path, manifest, identity=identity)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help="Start the explicitly synthetic API on loopback.")
    if parser.parse_args().serve:
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(demo_predictor, price_unit=PRICE_UNIT), host="127.0.0.1", port=8000,
                    access_log=False)
    else:
        predictor = demo_predictor()
        print(json.dumps({"model_id": predictor.model_id, "prediction": predictor.predict_one(EXAMPLE),
                          "price_unit": PRICE_UNIT}))


if __name__ == "__main__":
    main()
