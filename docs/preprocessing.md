# Feature engineering and preprocessing

## Approved data and split

Phase 03 uses the local sales population and group assignments defined in the [Phase 02 validation protocol](validation_protocol.md). `load_verified_development` checks the CSV fingerprint, sales and deduplication counts, split ID, partition support and each fold's group separation. A mismatch stops execution before the feature frame is returned. The loader projects development rows onto the feature allowlist and returns only development fold assignments. The holdout is accessed only for Phase 02 data and split checks.

## Feature contract

| Input | Type and construction |
| --- | --- |
| `property_type` | Nonblank text normalized by Unicode case folding and whitespace collapse. |
| `city` | Nonblank text with the same normalization. Kept as its own feature. |
| `location` | Nonblank text paired with normalized city in `city_location`. |
| `Area_in_Marla` | Positive numeric area in the source unit, represented as float64. |
| `baths` | Non-negative whole count. |
| `bedrooms` | Non-negative whole count. |

`select_features` projects a prepared dataset onto the six input fields. This excludes `price`, `price_log`, `purpose`, the export index, group and partition fields, and any additional columns. Inference and pipeline calls use exactly these six fields. Duplicate names, missing fields, extra columns at the pipeline boundary and empty batches are errors. Column input order can vary. A single record can be supplied as a one-row DataFrame.

Text normalization matches the Phase 02 group rule. `city_location` serializes the city and locality as a two-element JSON array, which preserves their boundaries even if labels contain punctuation. A standalone locality feature would pool identically named localities across cities, so the prepared representation uses city and the city–location pair. Original records and Phase 02 split assignments are preserved. `prepare_features` exposes the normalized, unencoded DataFrame for future models that accept categorical features.

`baths` and `bedrooms` remain separate. Total rooms, log area and fold-local rare-category handling are candidates for later tests. Their effect on performance is unmeasured. Price-derived features and target encoding are excluded.

## Numeric validation

The pipeline accepts JSON-style numeric values and the exact decimals produced by the CSV loader. Missing or incompatible types, including booleans and numeric strings, raise field-specific errors. NaN, infinity, float64 overflow and nonzero values that underflow to zero are rejected. Room counts are checked against the original numeric value so rounding a Decimal in float64 cannot hide a fractional count.

Area uses the positive normal float32 range, from approximately `1.175e-38` to `3.403e38`. Counts are bounded by `2**24` so the supported whole counts can be represented exactly if a later estimator uses float32. The limits define an interoperability range for numerical representations. They introduce no statistical outlier filter. No clipping or imputation is applied. Phase 02 retained its 43,566 analysis records. Both preprocessing paths accepted every development row. Holdout features were left untransformed.

## Fold-local processing and inference

`build_preprocessor(scale_numeric=False)` passes numeric values through unchanged for tree models and one-hot encodes property type, city and city–location. The linear option uses `scale_numeric=True` to add a `StandardScaler` on the three numeric columns. `ColumnTransformer` combines the branches, and the pipeline returns a CSR matrix. Use `get_feature_names_out()` for its numeric-first column order.

Each call creates an unfitted pipeline. Fit a separate instance on the four training folds and transform both training and validation rows with that instance. The audit checks the learned vocabularies, numeric means and population variances against training rows, and tests matching output width, feature order and finite sparse data. The number of columns can vary between folds when vocabularies differ. The fitted object defines the feature order for use on any later batch.

`OneHotEncoder(handle_unknown="ignore")` maps an unseen value to zeros in that field's block. For a new locality in a known city, the city block remains active. A new property type or city zeroes its own block, and a new city yields an unseen city–location pair. Input acceptance makes no claim about prediction quality in unsupported segments.

## Target and evaluation

Two candidate strategies are original reported price and `log1p(price)`. `transform_target` validates finite, positive observed prices and supports both strategies. `inverse_target` reverses the log strategy with `expm1` and rejects overflow. The helpers perform no fit or clipping. The prediction-domain policy for metrics such as Log RMSE belongs in the later development protocol. Synthetic tests check both round trips.

Use pooled out-of-fold MAE in original price units for model selection. Compare other planned metrics as described in the [validation protocol](validation_protocol.md). No strategy or feature set has a measured performance advantage at this stage.

## Reproducing the checks

Use the verified Python 3.13 isolated environment with `requirements-phase03.txt`. It references the Phase 02 pins and explicitly declares the SciPy version already installed in that environment. Run `python -m pip check` and `python -m unittest discover -s tests -v`. The tests use synthetic records and run without the original CSV. With the approved local CSV available, run [the preprocessing notebook](../notebooks/02_preprocessing.ipynb) in a fresh kernel to reproduce the development checks. Only aggregate output is retained.

## Limitations

The split groups observed profiles. Distinct properties can share a profile and repeat listings can appear under different profiles. Phase 01 examined the full snapshot, so the reserved partition provides internal evaluation. The source publisher, dates, currency, price semantics, measurement conversion and redistribution terms remain unresolved. See the [data card](data_card.md).

The tested scikit-learn 1.7.1 pin preserves the verified split and is outside the project's current supported security line. The existing isolated pip 26.3.1 is newer than the versions covered by the two packaging advisories previously identified. Package consistency is verified for this environment. A full dependency security review and supported-version revalidation remain for release. [scikit-learn security policy](https://github.com/scikit-learn/scikit-learn/security/policy), [CVE-2025-8869](https://github.com/advisories/GHSA-4xh5-x5gv-qwph), [CVE-2026-1703](https://github.com/advisories/GHSA-6vgw-5pg2-w6jp).
