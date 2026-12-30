# Phase 06 inference

The application uses the CatBoost trial #11 artifact evaluated in [Phase 05B](final_holdout_evaluation.md). The model was trained on 34,634 development rows. Its historical holdout MAE was 2,755,744.27 in reported price units and R² was 0.828410. Phase 06 checks inference behavior with synthetic inputs and keeps the approved evaluation record unchanged.

## Inference path

`src/inference.py` verifies the CatBoost and metadata SHA-256 values against the approved identity, then checks the metadata, CatBoost version, model feature order and categorical indices. It loads the verified bytes using CatBoost's native reader. The runtime uses the same `prepare_features` function as the evaluated model. The API loads the predictor once at startup and reports HTTP 503 if the approved artifact is unavailable.

The input has exactly six fields in the following contract. A DataFrame can provide these columns in any order. Its prediction series preserves the original row order and index.

| Field | Input |
| --- | --- |
| `property_type`, `city`, `location` | Nonblank Unicode strings, each up to 256 characters |
| `Area_in_Marla` | Positive, finite number in the approved float32 normal range |
| `baths`, `bedrooms` | Exact whole numbers from 0 through 16,777,216 |

Requests are limited to 4,096 bytes. The HTTP parser preserves decimal values for validation, rejects duplicate keys and returns 422 for invalid property data, 413 for a body over the limit and 415 for a different media type. Input records and predictions are omitted from application logs. The documented launchers disable HTTP access logging.

CatBoost handles unknown categories through its native categorical representation. Coverage of an unknown city or locality remains unverified. The prediction is a finite value in original dataset units. Negative predictions are clipped to zero, with no upper bound. The API marks the currency as unverified.

## Local Windows setup

From the repository root, use CPython 3.13.18 to create a separate virtual environment.

```powershell
python -m venv .venv-phase06-inference
$python = '.\.venv-phase06-inference\Scripts\python.exe'
& $python -m pip install --only-binary=:all: -r requirements-inference.txt
& $python -m pip check
& $python -B -m src.api
```

The app listens on `127.0.0.1:8000`. It expects `catboost_trial_11.cbm` and the original `artifact_metadata.json` in the local, ignored `.phase02-local/phase05b-final/` directory. Set `HOUSE_PRICE_ARTIFACT_DIR` to use another trusted local directory containing those exact files. Paths are configured by the local operator. HTTP clients cannot upload or select a model. The checked model SHA-256 is `586b3968df2fcd6e3c9fb0adcaee8d5042e18d775a3620c8e78d75f39d56c19e`.

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health'
$body = @{
    property_type = 'House'
    city = 'Karachi'
    location = 'Example Location'
    Area_in_Marla = 5
    baths = 2
    bedrooms = 3
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/predict' -ContentType 'application/json' -Body $body
```

The example is synthetic. A successful response contains `prediction`, `model_id`, `price_unit` equal to `original_dataset_unit` and `currency_verified` equal to false. Use `/docs` for the interactive OpenAPI view and `/openapi.json` for the schema.

## Local Docker run

Build the inference image locally. Copy only the two approved artifact files to an ignored directory and mount it read-only. The image runs as UID 10001 and its health check calls `/health`.

```powershell
docker build -t house-price-phase06:local .
$source = '.phase02-local/phase05b-final'
$mount = New-Item -ItemType Directory -Force '.phase02-local/phase06-model-mount'
Copy-Item -LiteralPath (Join-Path $source 'catboost_trial_11.cbm') -Destination $mount.FullName
Copy-Item -LiteralPath (Join-Path $source 'artifact_metadata.json') -Destination $mount.FullName
docker run --rm -d --name house-price-local -p 127.0.0.1:8000:8000 `
    --mount "type=bind,source=$($mount.FullName),target=/model,readonly" house-price-phase06:local
docker inspect --format '{{.State.Health.Status}}' house-price-local
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health'
docker stop house-price-local
```

## Tests and dependency scope

```powershell
python -m venv .venv-phase06-dev
$testPython = '.\.venv-phase06-dev\Scripts\python.exe'
& $testPython -m pip install --only-binary=:all: -r requirements-dev.txt
& $testPython -m pip check
& $testPython -B -m unittest discover -s tests -v
```

The tests fit small synthetic CatBoost fixtures in temporary directories. The GitHub Actions workflow uses the same commands on Windows and Ubuntu with read-only repository permissions. The inference environment omits Optuna, XGBoost and notebook tooling. The frozen preprocessing module imports scikit-learn and SciPy, so those packages remain in the runtime. CatBoost's metadata requires Matplotlib, which requires Pillow.

Pillow 13.0.0 remains affected by CVE-2026-137940. The risk acceptance covers isolated local development, synthetic tests and trusted artifact smoke checks. Keep untrusted images, ImageMath, model uploads and public service exposure outside that scope. Exact-version package advisory checks cover known package findings and have separate scope from host and container OS security reviews. [Pillow security advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).

Keep the raw CSV, manifest, profile identifiers, row-level results, verified model, local receipts and environments out of Git, the Docker image and the review archive. Dataset and model redistribution rights remain unverified. The output represents the reported price field, whose currency and asking-versus-sale basis are unverified. This snapshot does not establish current market-value accuracy. [Data card](data_card.md).
