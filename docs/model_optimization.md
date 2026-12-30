# Development hyperparameter optimization

## Frozen experiment

Phase 05A compares CatBoost and XGBoost on the Phase 02 development folds with the original reported price target. The [optimization configuration](../config/optimization_phase05.json) was frozen before the reference fits and trial sampling. Its SHA-256 is `7c27ebbd75ce4047473e27a83b84c9744f0daccf09c8ffa4d25b9fd178374e29`.

The run first reproduced E08 and E06 from the [Phase 04 protocol](../config/benchmark_phase04.json). All seven pooled and fold metrics must match the approved report within a relative tolerance of `1e-6`. The absolute tolerance is one original price unit for price-scale metrics and `1e-8` for R² and log RMSE. The gate also verifies OOF coverage and fold support. Only matching references can open the studies.

The original target, prediction bounds, development index, profile grouping and fold assignment are shared. The benchmark module supplies the approved model constructors, input representations and metric behavior. The holdout remains outside preprocessing, optimization and evaluation. No outer validation fold is used for early stopping or best-iteration selection.

## Search and resource policy

Each family has 12 sequential trials, five full folds per successful trial and the pooled OOF MAE objective. Optuna uses `TPESampler(seed=42)`, including its ten startup trials, and `NopPruner`. Reference fits and independent verification fits are outside the 24-trial budget. The two guided trials per study and the small total budget limit conclusions about the search spaces and parameter importance. Each trial records sampled, fixed and combined parameters, OOF coverage, fold metrics, times, state and any failure.

For CatBoost, each fold caches only the normalized six-column feature inputs. For XGBoost, each fold fits a fresh Phase 03 pipeline on its training side and caches the resulting sparse features and the corresponding validation transform. Cached objects carry their row indexes, contain no targets and are checked against the current fold before reuse. Model instances are created per fold and trial. Only one family cache is resident at a time. The cache stays in memory within a 128 MiB budget. A single dense float32 train or validation matrix is materialized for XGBoost at a time, under the existing 192 MiB guard. The matrix is released before processing the next stage. CPU estimator threads are limited to four and BLAS to one.

Trial times include per-fold model creation and any required densification. Shared fold preparation is timed separately. The independent winner runs fit fresh Phase 04 preprocessors and estimators. These reruns provide directly comparable training and prediction times against the reproduced original models. XGBoost's JSON value `"NaN"` denotes the native NaN missing sentinel. Ordinary zero observations remain valid. Omitted library settings use the pinned package versions.

## Selection rule

The four candidates are the reproduced original and independently verified optimized configuration for each family. Lowest pooled OOF MAE is the primary rule. Configurations within the frozen numerical tolerance prefer native categorical input, then the lower tree-count times depth-derived leaf upper bound. If those match, the existing original configuration has priority, followed by candidate ID for a deterministic tie. Metrics on unseen locations, fold variation and costs explain the decision but do not add post-hoc filters or weights.

Phase 05A reports R² as N/A for single-row and constant-target segments. Phase 04 files are preserved. All segment estimates are development OOF summaries and may be optimistic after using these folds for selection.

## Verified results

E08 and E06 reproduced every recorded pooled and fold metric exactly. Both studies finished with 12 completed trials, no failures and no pruned trials. Each trial covered 34,634 development rows. The independent reruns reproduced all recorded winner metrics exactly. Search took 238.0 seconds for CatBoost and 276.7 seconds for XGBoost. The full optimization stage took 595.0 seconds, including cache construction, importance calculation and the winner reruns. The initial reference fits are separate.

Price-scale errors below are measured in millions of original price units. Times are the summed fit and prediction durations on the five independent folds, including their respective processing steps.

| Configuration | Pooled MAE | RMSE | R² | Fold MAE SD | Fit / prediction, seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| CatBoost, trial #11 | 2.736 | 4.132 | 0.824 | 0.059 | 46.01 / 0.35 |
| XGBoost, trial #10 | 2.758 | 4.175 | 0.820 | 0.034 | 29.27 / 0.49 |
| CatBoost, E08 | 2.912 | 4.335 | 0.806 | 0.073 | 18.37 / 0.33 |
| XGBoost, E06 | 3.060 | 4.458 | 0.795 | 0.057 | 19.06 / 0.45 |
| Geographic median | 5.255 | 7.457 | 0.426 | 0.146 | 2.16 / 0.54 |
| Global median | 7.492 | 10.246 | −0.083 | 0.173 | <0.01 / <0.01 |

CatBoost reduced MAE by 176,023 units (6.04%) and RMSE by 203,243 units. XGBoost reduced MAE by 301,467 units (9.85%) and RMSE by 283,414 units. Both increased R² and reduced fold MAE variation. After optimization, log RMSE increased from 0.389 to 0.466 for CatBoost and 0.409 to 0.506 for XGBoost. The zero bound affected 12 and 16 predictions respectively. The objective remains original-unit MAE.

| Segment | Rows / groups | CatBoost MAE before → after | XGBoost MAE before → after |
| --- | ---: | ---: | ---: |
| Seen city–location | 34,236 / 16,995 | 2.905 → 2.728 | 3.052 → 2.749 |
| Unseen city–location | 398 / 371 | 3.489 → 3.427 | 3.692 → 3.531 |
| Above 30 million | 2,873 / 1,508 | 6.919 → 6.078 | 7.167 → 6.168 |
| At or below 5 million | 6,703 / 4,197 | 1.739 → 1.622 | 1.967 → 1.691 |
| Above 20 Marla | 383 / 336 | 6.078 → 5.880 | 6.550 → 5.673 |

Every reported MAE segment improved within its family, based on the per-segment comparisons. Large-price underprediction remains. The median signed error above 30 million fell from +5.757 to +4.669 million for CatBoost and from +6.320 to +4.621 million for XGBoost. For the same segment, underprediction rates fell from 89.0% to 84.8% and from 91.2% to 84.1%. At or below 5 million the median error remained negative, moving from −0.980 to −0.830 million and from −1.225 to −0.844 million. Unseen-pair CatBoost median signed error moved from −0.546 to −0.562 million despite improving segment MAE. This small segment still shows overprediction. The archive contains complete city, property type, price, area, location familiarity and profile-size results.

The final candidate is CatBoost trial #11 by lowest pooled OOF MAE. Its advantage over the verified XGBoost runner-up is 22,066 original price units on these development rows. XGBoost trained faster, had lower fold variation, and performed better above 20 Marla. Its largest dense training array was 138.4 MiB and its sparse fold cache was 12.5 MiB. CatBoost used the 34.8 MiB native feature cache with no dense one-hot array. The final candidate JSON records the full constructor configuration and environment. Its SHA-256 is `b1cda2f74371062196f375a84532aa84d37ed747346a6d0a34b2d47af371829b`.

## Reproduction

Install `requirements-phase05a.txt` in a dedicated 64-bit Python 3.13 environment. The run used Optuna 4.8.0, CatBoost 1.2.10, XGBoost CPU 3.3.0 and the unchanged Phase 04 package versions. The approved raw CSV is required locally. Use the original Phase 04 aggregate JSON from its review archive or the verified local copy.

```text
python -m pip check
python -m unittest discover -s tests -v
python -m src.optimization --phase04-results .phase02-local/phase04/benchmark_results.json --work-dir .phase02-local/phase05a --candidate-output config/final_candidate.json
```

The runner writes an aggregate journal for each family and refuses to restart an existing study. It writes no fold model, raw prediction or feature artifact. Use a new explicitly named work directory and candidate path for a separately approved reproduction. The [optimization notebook](../notebooks/04_model_optimization.ipynb) renders the verified run aggregates. The archived [final candidate](../config/final_candidate.json) and [evaluation plan](phase05b_evaluation_plan.md) are the Phase 05B review inputs.

## Security and open risks

The exact-version PyPI advisory scan checked 67 installed distributions with zero query errors. It flagged inherited Pillow 13.0.0 for CVE-2026-137940, a moderate availability issue in ImageMath. The advisory lists no patched release. The benchmark processes the approved CSV and renders its own plots. Its workflow does not invoke ImageMath on untrusted inputs. [Pillow advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9), [PyPI JSON API](https://docs.pypi.org/api/json/).

The existing scikit-learn 1.7.1 pin is outside the supported security line. CPython 3.13.7 also predates later 3.13 security fixes. The package query does not cover the interpreter, bundled native libraries or all possible advisories. Model and split dependencies were preserved to reproduce Phase 04 and verify the selected configuration. Review release blockers before accessing the holdout. Any environment change requires independent approval and split and development parity checks. [scikit-learn security policy](https://github.com/scikit-learn/scikit-learn/security/policy), [CPython 3.13 maintenance and security releases](https://peps.python.org/pep-0719/).
