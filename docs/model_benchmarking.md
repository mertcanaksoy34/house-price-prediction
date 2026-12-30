# Development model benchmark

## Evaluation scope

Phase 04 compares the nine configurations in [the frozen protocol](../config/benchmark_phase04.json). The file was recorded before the first fit. It fixes the model parameters, representation, target scale, thread counts, seed, diagnostic bands, metrics and prediction policy. The effective configuration SHA-256 is `659cb0e5c726178846d187f62e387cf72674930aac895d2c31f5f491a046b670`.

The Phase 03 loader verifies the approved data fingerprint and split before exposing development features, target, group IDs and fold labels. Their indexes must match. Only the six allowed features enter preprocessing. Each of 34,634 development rows receives one out-of-fold prediction per experiment. The five group-disjoint fold assignments are unchanged. The reserved holdout provides no feature, target or performance input to this benchmark.

## Baselines and models

| Experiments | Representation | Target |
| --- | --- | --- |
| E01 | Global median of the training targets | Original |
| E02 | Geographic training medians, with at least five distinct training groups per segment | Original |
| E03, E04 | Ridge with scaled numeric features and sparse one-hot categories | Original, log1p |
| E05 | Random Forest with unscaled numeric features and sparse one-hot categories | Original |
| E06, E07 | XGBoost histogram trees with fold-local one-hot features converted to dense float32 | Original, log1p |
| E08, E09 | CatBoost with normalized property type, city and city–location as native categorical inputs | Original, log1p |

The geographic baseline tries city–location and property type first, then city and property type, then property type and then the training global median. Support counts distinct profile groups. Segment medians are calculated over the corresponding training rows. They are used only for this baseline. Fallback use is reported per validation fold.

Each model and learned preprocessing object is fresh for each fold. XGBoost uses `NaN` as its missing sentinel. Dense float32 preserves numeric zeros and inactive one-hot indicators as observed zeros. The synthetic DMatrix test counts explicit zero entries as present and NaN as missing. Before the run, the largest expected dense matrix was 145,073,852 bytes for training and 36,269,772 bytes for validation. Each conversion is checked against a 192 MiB limit. The training array is released after fitting and before validation conversion. Library allocations are additional. [XGBoost sparse and dense behavior](https://xgboost.readthedocs.io/en/stable/faq.html#why-do-i-see-different-results-with-sparse-and-dense-data).

CatBoost learns its categorical statistics from the training fold. It receives no evaluation set, uses the fixed iteration count, and disables best-model selection and file writing. No experiment uses early stopping or hyperparameter search. [CatBoost fit options](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_fit).

## Prediction and metrics

Original-target and log-target predictions are evaluated in original price units. The log target uses `log1p` and `expm1`. Nonfinite predictions and inverse overflow are errors. Negative original-scale predictions are set to zero, with the count, rate and pre-clipping MAE reported when applicable. No upper clipping is applied.

Ranking uses pooled OOF MAE. RMSE, median absolute error, R², log RMSE, P90 absolute error and median signed error provide additional context. Signed error is actual minus predicted. Positive values indicate underprediction. Fold MAE standard deviation is the sample standard deviation across five folds. It describes variation across these folds, not a confidence interval. Training and prediction times include the corresponding feature preparation.

Error reports include city, property type, fixed original-price and area bands, fold-local seen and unseen city–location pairs, and development profile size. Profile size uses one row, two to four rows and at least five rows. The city–location vocabulary for this diagnostic is rebuilt from the corresponding training fold. Every segment reports row and group support.

## Findings from the frozen run

CatBoost with the original target had the lowest pooled MAE at 2.912 million original price units. It improved on the global median by 61.13% and the geographic median by 44.58%. The geographic baseline itself improved on the global median by 29.87%. It used the city–location and type median for 31,114 decisions, the city and type median for 3,475, and the type median for 45. No validation row reached its global fallback.

The original target produced lower pooled MAE for all three paired families. The log-target CatBoost had lower median absolute error and lower MAE on the 398 rows with unseen city–location pairs. On that segment the original and log versions had MAEs of 3.489 million and 3.391 million respectively. This group comprises 371 profiles. It is a small internal segment, and the comparison is descriptive.

For the leading experiment, prices above 30 million had a 6.919 million MAE and a positive median signed error of 5.757 million, indicating underprediction. Prices at or below 5 million had a negative median signed error of 0.980 million in magnitude, indicating overprediction. Areas above 20 Marla had a 6.078 million MAE across 383 rows and 336 groups. Original-target Ridge produced 565 negative OOF predictions. Its MAE before the common zero bound was 3.896 million, compared with 3.871 million afterward. Log-target Ridge had a 24.535 million RMSE and negative R² after inverse transformation. Its large errors receive much greater weight in RMSE than in MAE.

For Phase 05, the two candidates are CatBoost and XGBoost. Original-target CatBoost leads pooled MAE, trained across the five folds in 27.4 seconds and uses the native categorical representation. Original-target XGBoost was the strongest alternative family at 3.060 million MAE. It had lower fold MAE standard deviation, 0.057 million versus 0.073 million, and took 44.7 seconds with the dense representation. The CPU XGBoost wheel and bounded batch densification are part of its operational cost. These findings prioritize experiments for development and do not select a final model.

## Reproduction

Use a 64-bit Python 3.13 isolated environment with `requirements-phase04.txt`. The verified run used scikit-learn 1.7.1, SciPy 1.18.1, XGBoost CPU 3.3.0 and CatBoost 1.2.10. Earlier packages were preserved. Experiments and folds run sequentially. BLAS is limited to one thread and tree estimators to four. The XGBoost CPU wheel is available for x86-64 Windows and Linux. [XGBoost CPU releases](https://pypi.org/project/xgboost-cpu/3.3.0/), [CatBoost release files](https://pypi.org/project/catboost/1.2.10/).

```text
python -m pip check
python -m unittest discover -s tests -v
python -m src.benchmark --output .phase02-local/phase04/benchmark_results.json
```

Provide the approved local CSV to run the benchmark. The CLI writes aggregate results only and refuses to replace an existing output file. The [benchmarking notebook](../notebooks/03_model_benchmarking.ipynb) reads the exact run aggregates, validates their fingerprints against the current dataset, split and configuration, and renders the results in a fresh kernel. It also supports an explicit recompute option.

## Limitations

These are internal development comparisons on one previously examined snapshot. Profile groups can merge distinct properties or miss repeat listings with different attributes. The reserved holdout lacks Room records, and rare development segments have limited group support. Geographic and temporal generalization remain open. Currency, dates, source provenance and price semantics remain unresolved. The historical 0.8653 R² used pre-split target encoding and supplies no benchmark threshold.

The tested scikit-learn version is outside the upstream supported security line. The locked benchmark preserves the split behavior. Targeted checks of the two newly added model packages and an environment consistency check do not constitute a complete dependency security audit. Revalidate the split and benchmark when reviewing supported versions for release. [scikit-learn security policy](https://github.com/scikit-learn/scikit-learn/security/policy), [XGBoost advisories](https://github.com/dmlc/xgboost/security/advisories), [CatBoost advisories](https://github.com/catboost/catboost/security/advisories).
