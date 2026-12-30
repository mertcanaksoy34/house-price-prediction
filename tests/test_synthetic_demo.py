import json
from io import StringIO
import math
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.synthetic_demo import EXAMPLE, MODEL_ID, main


class SyntheticDemoTests(unittest.TestCase):
    def test_cli_uses_artificial_price_units_and_model_id(self):
        stream = StringIO()
        with patch("sys.argv", ["synthetic_demo"]), redirect_stdout(stream):
            main()
        result = json.loads(stream.getvalue())
        self.assertEqual(result["model_id"], MODEL_ID)
        self.assertEqual(result["price_unit"], "synthetic_units")
        self.assertTrue(math.isfinite(result["prediction"]))

    def test_serve_uses_synthetic_model_and_price_units(self):
        with patch("sys.argv", ["synthetic_demo", "--serve"]), patch("uvicorn.run") as serve:
            main()
        serve.assert_called_once()
        with TestClient(serve.call_args.args[0]) as client:
            self.assertEqual(client.get("/health").json()["model_id"], MODEL_ID)
            result = client.post("/predict", json=EXAMPLE)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["model_id"], MODEL_ID)
            self.assertEqual(result.json()["price_unit"], "synthetic_units")
            self.assertTrue(math.isfinite(result.json()["prediction"]))
