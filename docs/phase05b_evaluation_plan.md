# Phase 05B final evaluation plan

## Approval and verification

Obtain independent approval of [the frozen candidate](../config/final_candidate.json), the environment and this evaluation plan before opening the holdout. Confirm the dataset SHA-256, Phase 02 split ID, source hashes, candidate fingerprint, feature allowlist, prediction policy and exact package versions. Review the inherited Pillow advisory, the unsupported scikit-learn pin and the older CPython patch level. If environment changes are approved, verify the split and development score parity before authorizing holdout use.

## Fit on the 34,634 development rows

Fit the candidate once with all development rows and their original reported prices. Apply the exact frozen constructor parameters. Learn any one-hot vocabularies from development alone. For CatBoost, use the normalized categorical fields and native model handling. For XGBoost, use the approved fold pipeline in its full-development form, dense float32 and the NaN missing sentinel. Plan memory before fitting and use bounded inference batches where necessary. Fit global and geographic median baselines on development targets from the same population. Geographic median uses the same hierarchy and at least five distinct development profile groups for a segment.

## Evaluate the 8,932 holdout rows once

Use the existing group-separated holdout. Apply the development-fitted representation to holdout inputs. Produce and freeze aligned predictions for the candidate and both baselines before accessing holdout targets for metric calculation. Apply the same finite-prediction and lower-bound policy. Report original-unit MAE, RMSE, median absolute error, R², log RMSE, P90 absolute error and median signed error. Report negative predictions and pre-clipping MAE when applicable.

Use the frozen bands for reported price and Marla. Analyze city, property type, price bands, area bands, signed error, seen and unseen city–location pairs relative to development, and profile size within the evaluated partition. Report row and distinct group counts. Use N/A for R² if a segment has one row or constant targets. The holdout contains no Room records. Share aggregate results only.

## Interpret the evaluation

This evaluation is internal to the fixed source snapshot. Its scope is unseen observed profiles in represented areas. The historical experiment accessed information from the full snapshot, including pre-split target statistics. Geographic and temporal generalization require separately approved data or experiments. Preserve the frozen configuration and report the outcome even if results are weaker than development. If the project is revised after viewing the holdout, obtain a fresh evaluation set for claims about the revised model.
