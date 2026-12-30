import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from src.api import EXAMPLE, MAX_BODY_BYTES, create_app
from src.inference import ArtifactError, PredictionError, load_predictor
from src.preprocessing import FEATURE_COLUMNS
from test_inference import synthetic_artifact


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.path, cls.metadata, cls.identity, _ = synthetic_artifact(Path(cls.temp.name))

    def setUp(self):
        self.loader = Mock(side_effect=lambda: load_predictor(self.path, self.metadata, identity=self.identity))
        self.client = self.enterContext(TestClient(create_app(self.loader)))

    def test_startup_loads_once_and_prediction_response_is_explicit_about_units(self):
        health = self.client.get("/health")
        self.assertEqual(health.json(), {"status": "ok", "ready": True, "model_id": "synthetic-test"})
        result = self.client.post("/predict", json=EXAMPLE)
        self.assertEqual(result.status_code, 200)
        reference = load_predictor(self.path, self.metadata, identity=self.identity)
        self.assertEqual(result.json(), {"prediction": reference.predict_one(EXAMPLE),
                                        "model_id": "synthetic-test", "price_unit": "original_dataset_unit",
                                        "currency_verified": False})
        self.client.post("/predict", json=EXAMPLE)
        self.loader.assert_called_once()

    def test_unavailable_model_is_not_ready_and_does_not_disclose_paths(self):
        loader = Mock(side_effect=ArtifactError("Sensitive path example"))
        with TestClient(create_app(loader)) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 503)
            self.assertEqual(health.json(), {"status": "unavailable", "ready": False})
            response = client.post("/predict", json=EXAMPLE)
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("Sensitive", response.text)
        loader.assert_called_once()

    def test_model_output_failure_is_generic(self):
        predictor = Mock()
        predictor.predict_one.side_effect = PredictionError("Internal or sensitive details")
        with TestClient(create_app(lambda: predictor)) as client:
            result = client.post("/predict", json=EXAMPLE)
            self.assertEqual(result.status_code, 500)
            self.assertEqual(result.json(), {"detail": "Model prediction failed."})

    def test_http_422_schema_and_exact_decimal_validation(self):
        bad = [
            b'[]', b'{"city":"one","city":"two"}', b'{', b'{"city":"\xff"}',
            json.dumps({**EXAMPLE, "price": 100}).encode(),
            json.dumps({**EXAMPLE, "baths": True}).encode(),
            json.dumps({**EXAMPLE, "location": ""}).encode(),
            json.dumps({**EXAMPLE, "Area_in_Marla": "5"}).encode(),
        ]
        request = json.dumps(EXAMPLE)
        bad.extend(request.replace('"baths": 2', '"baths": ' + value).encode()
                   for value in ("1e-400", "2.00000000000000000001", "NaN", "Infinity", "-1", "16777217"))
        bad.extend(request.replace('"Area_in_Marla": 5', '"Area_in_Marla": ' + value).encode()
                   for value in ("1e-400", "1e400", "0", "-5"))
        for text in bad:
            with self.subTest(text=text):
                result = self.client.post("/predict", content=text, headers={"content-type": "application/json"})
                self.assertEqual(result.status_code, 422)
        exact = request.replace('"baths": 2', '"baths": 2.0000')
        result = self.client.post("/predict", content=exact, headers={"content-type": "application/json"})
        self.assertEqual(result.status_code, 200)

    def test_content_type_and_body_size_with_or_without_content_length(self):
        headers = {"content-type": "application/json"}
        full = self.client.post("/predict", content=b"x" * (MAX_BODY_BYTES + 1), headers=headers)
        self.assertEqual(full.status_code, 413)
        streamed = self.client.post("/predict", content=iter([b"x" * MAX_BODY_BYTES, b"y"]), headers=headers)
        self.assertEqual(streamed.status_code, 413)
        wrong_type = self.client.post("/predict", content=b"{}", headers={"content-type": "text/plain"})
        self.assertEqual(wrong_type.status_code, 415)

    def test_openapi_describes_exactly_the_six_input_fields(self):
        result = self.client.get("/openapi.json")
        operation = result.json()["paths"]["/predict"]["post"]
        body = operation["requestBody"]["content"]["application/json"]
        self.assertEqual(body["schema"]["required"], list(FEATURE_COLUMNS))
        self.assertFalse(body["schema"]["additionalProperties"])
        self.assertEqual(body["example"], EXAMPLE)
        self.assertEqual(self.client.get("/docs").status_code, 200)
