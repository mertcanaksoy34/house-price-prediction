# House Price Prediction

[![Tests](https://github.com/mertcanaksoy34/house-price-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/mertcanaksoy34/house-price-prediction/actions/workflows/tests.yml)

## Project overview

This project predicts the reported price of properties marked **For Sale** from six listing fields. I used group-aware validation to keep records with the same observable property profile together, compared two median baselines with several regressors, and evaluated the selected CatBoost model once on a reserved holdout. The same model can run locally through a Python interface or FastAPI.

## Dataset

The local CSV has **99,499 rows and 9 columns**. After filtering to eligible sales records and removing exact repeats, the analysis uses **43,566 rows and 21,708 profile groups** across five cities. The six model inputs are `property_type`, `city`, `location`, `Area_in_Marla`, `baths` and `bedrooms`.

The project records Gigasheet as its dataset reference. The primary publisher, data collection dates, currency, price basis and redistribution rights remain unverified. The CSV and real model stay outside the repository. [Dataset reference](https://www.gigasheet.com/sample-data/house-prices-2023-dataset) · [Data card](docs/data_card.md)

## Project architecture

```mermaid
flowchart LR
    A[EDA and sales preparation] --> B[Profile-group split]
    B --> C[Development folds]
    B --> H[Reserved holdout]
    C --> D[Fold-local preprocessing and benchmarking]
    D --> E[Optuna and frozen CatBoost candidate]
    E --> F[Fit on full development]
    F --> G[One-time holdout evaluation]
    H --> G
    F --> I[Verified local inference]
```

## Experimental methodology

- Exact repeats were identified using the observed fields, excluding the export index. Different reported prices for the same profile were retained. Profile groups use normalized property attributes and exclude the target.
- The split reserves **8,932 holdout rows** and leaves **34,634 development rows** for five `GroupKFold` folds. All records from a profile group stay together. Fitted preprocessing and geographic medians use only each fold's training rows.
- Models were ranked by **pooled out-of-fold MAE** in original reported price units. The Optuna studies used 12 trials each for CatBoost and XGBoost. CatBoost trial #11 won the development comparison with the original target.
- The frozen CatBoost model was fit once on all development rows. Its predictions and both baseline prediction vectors were hashed before the holdout targets were opened for metrics. [Validation protocol](docs/validation_protocol.md) · [Benchmark](docs/model_benchmarking.md) · [Optimization](docs/model_optimization.md)

## Results

**Development OOF** · 34,634 predictions per model

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| **CatBoost trial #11** | **2,736,000.03** | 4,131,813.23 | 0.823846 |
| Geographic Median | 5,254,558.79 | 7,457,352.82 | 0.426175 |
| Global Median | 7,492,389.67 | 10,245,728.55 | −0.083168 |

**Final holdout** · 8,932 rows and 4,342 groups

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| **CatBoost trial #11** | **2,755,744.27** | **4,097,435.82** | **0.828410** |
| Geographic Median | 5,298,201.86 | 7,559,763.62 | 0.415905 |
| Global Median | 7,602,435.18 | 10,255,384.29 | −0.074908 |

CatBoost reduced holdout MAE by **63.75%** versus Global Median and **47.99%** versus Geographic Median. Errors are in original reported price units. [Full holdout report](docs/final_holdout_evaluation.md) · [Development chart](assets/development-oof-mae.png) · [Aggregate results](reports/)

![Horizontal bars comparing the holdout MAE of CatBoost and two median baselines](assets/holdout-mae.png)

## Error analysis

- Above 30 million, CatBoost underpredicted **83.75%** of 720 rows (362 groups). The median signed error was **+4.67 million**.
- At or below 5 million, it overpredicted **81.62%** of 1,795 rows (1,060 groups). The median signed error was **−1.02 million**. Signed errors use actual minus prediction.
- Unseen city–location pairs had a higher MAE, **3.25 million** versus **2.75 million** for seen pairs. The unseen segment contains only 74 rows and 72 groups. The holdout contains **no Room records**. [Price-band chart](assets/holdout-price-band-errors.png) · [Segment metrics](reports/holdout_segments.json)

## Repository structure

```text
assets/                  Figures generated from the aggregate reports
config/                  Frozen experiment and evaluation contracts
docs/                    Methodology, holdout and inference
notebooks/               EDA, preprocessing, benchmark and optimization
reports/                 Development OOF and final holdout aggregates
scripts/plot_portfolio.py  README figure generation
src/                     Data preparation, modeling and local inference
tests/                   Synthetic and contract tests
.github/workflows/       Windows and Ubuntu CI
Dockerfile               Local inference image
```

The root `main.py`, `model_logs/` and `model_*summary*.csv` are **legacy experiments** kept for traceability. They used pre-split target encoding and an obsolete evaluation approach. The current pipeline uses `src/` and the frozen configurations. The four notebooks retain their source cells. Stored execution outputs were removed from the publication copy.

## Getting started

Use 64-bit Python 3.13. The commands below use a POSIX shell. On Windows, create the same environment with `py -3.13 -m venv .venv` and run the following Python commands with `.\.venv\Scripts\python.exe`.

```bash
git clone https://github.com/mertcanaksoy34/house-price-prediction.git
cd house-price-prediction
python -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-dev.txt
python -m pip check
python -B -m unittest discover -s tests -v
python -B -m src.synthetic_demo
```

The synthetic demo fits a small disposable model using artificial inputs and targets. The CLI and API both return `synthetic_units` and the model ID `synthetic-catboost-demo`. To try the demo API, run `python -B -m src.synthetic_demo --serve` and open `http://127.0.0.1:8000/docs`.

For the **approved model**, install `requirements-inference.txt` in a separate environment. Place the trusted `catboost_trial_11.cbm` and matching `artifact_metadata.json` in a private directory. Both files are required and neither is included in this repository.

```bash
# Set this path to a private directory containing the two approved files.
export HOUSE_PRICE_ARTIFACT_DIR="/path/to/approved-artifacts"
python -B -m src.api
```

For Docker, stop the local server before reusing port 8000. Mount a directory containing only those two approved files.

```bash
docker build -t house-price:local .
docker run --rm -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$HOUSE_PRICE_ARTIFACT_DIR,target=/model,readonly" house-price:local
```

Check `http://127.0.0.1:8000/health`. The normal API returns 503 when its verified artifact is unavailable. Full experimental reproduction requires the authorized CSV, original split manifest, historical environment and verification records. The public reports and figures can be inspected without those inputs. [Inference and API guide](docs/inference.md) · [Frozen manifest](docs/frozen_split_manifest.md)

## Limitations

The holdout is internal to one snapshot. A profile group is a proxy based on observed attributes, and actual property identity is unknown. The original publisher and collection period are unverified. The currency and whether the reported price is an asking price or a completed sale amount remain unknown. Current market value, temporal performance and external geographic performance require separate evidence. The local API and Docker workflow have a private-use scope. [Data card](docs/data_card.md) · [Security notes](docs/inference.md#tests-and-dependency-scope)

## License

The source code is licensed under [Apache License 2.0](LICENSE). Dataset usage and model or data redistribution rights require verification with the relevant rights holders.
