# Validation protocol

## Estimation scope

The main scenario is predicting the reported price of a previously unseen observable property profile in represented areas. This split provides internal evaluation on one local snapshot. Phase 01 examined the full snapshot and the same dataset was used for historical experiments. An independent external evaluation would require newly obtained, documented data after the model and its evaluation protocol are frozen.

## Group definition

The `profile-v1` key combines city, location, property type, area in Marla, bathroom count and bedroom count. Sales scope is fixed. Text is case-folded and runs of Unicode whitespace are collapsed to one space with leading and trailing whitespace removed. Original category spelling is retained in the analysis frame. Area values use exact decimal equality with redundant trailing zeroes removed from the group representation. No proximity bin or rounding tolerance is applied.

The implementation hashes a versioned JSON array with SHA-256. Price, transformed price and export index never enter the payload. The group represents properties with the same measured profile. It can merge different properties, and genuine duplicate properties can escape it if fields differ. On the audited file, 21,708 original profiles produced 21,708 normalized groups. Text normalization merged zero original profiles and affected zero rows. The largest deduplicated profile contains 184 rows.

Deduplication gives each exact observation one vote. For a later repeat-weight sensitivity check, retain eligible copies, preserve their group assignments and compare the change in development evaluation alongside the primary protocol. Any comparison should acknowledge the unverified property-level identity.

## Frozen holdout and development folds

| Setting | Value |
| --- | --- |
| Dataset SHA-256 | `ec39691461232eefd60cf32e3b72db166eb08cedebd0fbf8b748dc05d1b54ba8` |
| Base commit | `8959df55e356c3f97b32906fbeddf162077b76bd` |
| Group definition | `profile-v1` |
| Split version | `group-holdout-v1` |
| Split ID | `group-holdout-v1-9d6d76f971fd588e3fe3cf55ef2b4130d676430ca401ce1bdc247c1d65874476` |
| Holdout algorithm | `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` on sorted unique group IDs |
| Development CV | `GroupKFold(n_splits=5, shuffle=False)` with stable group order and actual group sizes |
| Verified scikit-learn | 1.7.1 |

The 20% setting applies to groups. Positive price is an eligibility rule and exact deduplication compares all observed fields. Once that population is defined, the split uses group IDs alone. Development folds use the number of retained rows per group to balance support. The seed was fixed before splitting. The split ID covers the data fingerprint, split parameters, holdout groups and development validation fold assignments. Rebuild in memory and compare the ID to this record before any later use. Record a new version if the input fingerprint or protocol changes.

| Partition | Rows | Row share | Groups | Group share | Largest group |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 34,634 | 79.50% | 17,366 | 80.00% | 184 |
| Holdout | 8,932 | 20.50% | 4,342 | 20.00% | 106 |

Development–holdout group overlap is **0**. Each development row belongs to exactly one validation fold. Each holdout row has no development fold assignment.

| Fold | Training rows | Validation rows | Training groups | Validation groups | Group overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 27,707 | 6,927 | 13,895 | 3,471 | 0 |
| 2 | 27,707 | 6,927 | 13,892 | 3,474 | 0 |
| 3 | 27,707 | 6,927 | 13,892 | 3,474 | 0 |
| 4 | 27,707 | 6,927 | 13,892 | 3,474 | 0 |
| 5 | 27,708 | 6,926 | 13,893 | 3,473 | 0 |

| Segment | Development rows | Holdout rows |
| --- | ---: | ---: |
| Karachi | 12,679 | 3,379 |
| Lahore | 11,684 | 2,861 |
| Islamabad | 5,237 | 1,391 |
| Rawalpindi | 3,784 | 1,016 |
| Faisalabad | 1,250 | 285 |
| House | 23,112 | 6,061 |
| Flat | 9,866 | 2,512 |
| Upper Portion | 1,008 | 204 |
| Lower Portion | 440 | 107 |
| Penthouse | 142 | 33 |
| Farm House | 54 | 15 |
| Room | 12 | 0 |

All cities are represented in both sets. Karachi is 36.61% of development and 37.83% of holdout. Lahore is 33.74% of development and 32.03% of holdout. The holdout contains no Room records and supports no Room-specific performance estimate. The largest profiles carry more weight than singleton groups. Report row and group support for final segments, and use a group-aware uncertainty calculation when appropriate. A category imbalance is an evaluation limitation, so the fixed split is retained.

Group IDs and row assignments remain in memory. If an operational manifest is later required, store it under the ignored `.phase02-local/` directory and keep it outside Git and the review ZIP. [GroupShuffleSplit documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.GroupShuffleSplit.html), [GroupKFold documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.GroupKFold.html).

## Modeling and final evaluation

1. Keep the holdout reserved for one final evaluation of a frozen candidate. Use only development rows for target EDA and model decisions. Full-data checks cover data quality, scope, repeat structure and split support.
2. For each development fold, train on the development rows assigned to the other four folds. Fit any learned transformation inside that training fold. All models and baselines use the same fold assignments.
3. Select using pooled out-of-fold **MAE in original price units**, with individual fold scores reported for stability. Use the development medians as training-only baseline estimates within each fold. Decide on feature and hyperparameter settings without consulting holdout targets.
4. Refit the chosen configuration on all development data. Apply the fitted transformations to the holdout and report performance once. Report baseline, segment support and systematic bias alongside overall metrics.

| Metric | Planned interpretation |
| --- | --- |
| MAE | Primary model selection metric and typical price-scale error. |
| RMSE | Large errors receive greater weight. |
| Median Absolute Error | Median size of an individual error. |
| R² | Fractional measure relative to the evaluation target mean, with negative values possible. |
| Log RMSE | RMSE of `log1p` prices. Define how to handle predictions outside the valid price domain on development data before evaluation. |
| P90 Absolute Error | Upper-tail size of an individual error. |
| Median Signed Error | Median of actual minus predicted. Positive values indicate underprediction. |

The historical 0.8653 R² came from a pre-split target encoding experiment. It remains a historical record and provides no acceptance threshold for the revised protocol.

## Separate geographic and temporal tests

For unseen locality performance, hold out whole normalized city–location blocks. For unseen city performance, use leave-one-city-out as a stress test with city-level support, acknowledging the five-city scope. These tests answer different questions from the primary split. A temporal test requires verified collection dates and a forward-only split with property groups crossing the boundary handled explicitly.

## Execution environment

The local check used 64-bit Windows, CPython 3.13.7, pip 26.3.1 and the direct dependencies pinned in `requirements-phase02.txt`. The isolated `.venv-phase02` was used for the synthetic tests and a fresh Jupyter kernel. A separate package consistency check passed. The review archive records the resolved package versions. Declared dependencies and binary imports were verified for this environment.

Create a fresh Python 3.13 virtual environment, install the requirements there and select its Python kernel for `notebooks/01_eda.ipynb`. Run the synthetic tests from the repository root with `python -m unittest discover -s tests -v`. Provide the original CSV locally and compare the fingerprint and split ID in the notebook against this document.

Phase 01's [CVE-2025-8869](https://github.com/advisories/GHSA-4xh5-x5gv-qwph) and [CVE-2026-1703](https://github.com/advisories/GHSA-6vgw-5pg2-w6jp) concern the earlier local pip versions. The Phase 02 environment uses pip 26.3.1. The scikit-learn pin records the tested splitter version and is outside the project's current supported security line. The compatibility check covers this workflow and does not serve as a full dependency security audit. [scikit-learn security policy](https://github.com/scikit-learn/scikit-learn/security/policy).
