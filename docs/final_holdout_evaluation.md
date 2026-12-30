# Phase 05B final holdout evaluation

Run `phase05b-c37e1c6e337f444e9efbb026399576f6` completed once on December 30, 2026. The [execution protocol](../config/final_holdout_phase05b.json) records the frozen identity checks and single-attempt rule. The [approved plan](phase05b_evaluation_plan_v2.md) defines the evaluation sequence and limits.

## Evaluation population and procedure

The verified snapshot contains 43,566 eligible sales records and 21,708 observable profile groups. Development contains 34,634 records across 17,366 groups. Holdout contains 8,932 records across 4,342 groups. Group overlap is zero. All development fold assignments match the validated manifest.

CatBoost trial #11 fit once on the full development set with the exact constructor and original-price target from the frozen candidate. The Global Median and Geographic Median baselines used the same development targets. Geographic Median used an eligible city–location and property type median for 8,159 predictions, city and property type for 768, and property type for 5. No record needed the global fallback. Eligibility required five distinct development profile groups.

The runner saved the native model and verified it against 32 fixed development positions, with an exact prediction match after loading. Holdout CatBoost predictions came from that reloaded artifact. The runner recorded a file SHA-256 and individual hashes for the three aligned holdout prediction vectors before releasing holdout targets for metric calculation. All three models had zero negative predictions on holdout. Pre-clipping MAE is N/A.

## Final holdout results

Price errors use the original reported price units. Signed error is actual minus prediction. A positive signed error indicates underprediction.

| Model | MAE | RMSE | Median absolute error | R² | Log RMSE | P90 absolute error | Median signed error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost trial #11 | 2,755,744 | 4,097,436 | 1,769,927 | 0.8284 | 0.4080 | 6,570,542 | −279,182 |
| Global Median | 7,602,435 | 10,255,384 | 5,700,000 | −0.0749 | 0.8439 | 17,700,000 | 0 |
| Geographic Median | 5,298,202 | 7,559,764 | 3,500,000 | 0.4159 | 0.6208 | 12,500,000 | −200,000 |

CatBoost reduced MAE by 63.75% versus Global Median and 47.99% versus Geographic Median.

## Historical development OOF results

| Model | OOF MAE | OOF RMSE | OOF R² | Holdout MAE change |
| --- | ---: | ---: | ---: | ---: |
| CatBoost trial #11 | 2,736,000 | 4,131,813 | 0.8238 | +0.72% |
| Global Median | 7,492,390 | 10,245,729 | −0.0832 | +1.47% |
| Geographic Median | 5,254,559 | 7,457,353 | 0.4262 | +0.83% |

CatBoost holdout MAE rose by 19,744 reported price units, while RMSE fell by 34,377 and R² increased by 0.0046. These measures summarize different error properties on different partitions. Development OOF models were fit separately on the training folds. The holdout model used all development rows. This comparison is descriptive. The CatBoost development OOF had 12 clipped negative predictions.

## Segment error

The price-band pattern continued from development. CatBoost underpredicted 83.75% of holdout records above 30 million, with median signed error +4.67 million (720 rows, 362 groups). The OOF rate was 84.79%. It overpredicted 81.62% of holdout records at or below 5 million, with median signed error −1.02 million (1,795 rows, 1,060 groups). The OOF rate was 78.29%. Overall holdout MAE therefore hides systematic differences across the price range.

Karachi had the highest city MAE at 3.10 million (3,379 rows, 1,365 groups). Unseen city–location pairs had MAE 3.25 million (74 rows, 72 groups), compared with 2.75 million for seen pairs (8,858 rows, 4,270 groups). The unseen support is limited. Farm house (15 rows, 14 groups) and penthouse (33 rows, 31 groups) also have limited support. Room has zero holdout records.

The review bundle contains aggregate segment metrics for each model, covering every observed frozen city, property type, price band, area band, city–location seen status and profile size. Each row includes record and distinct profile support. Constant-target and single-record segments have a null R². R² within target bands is affected by the restricted target variance.

## Artifact, verification and limits

The exact evaluated model is stored locally at `.phase02-local/phase05b-final/catboost_trial_11.cbm`. It is 6,484,060 bytes, with SHA-256 `586b3968df2fcd6e3c9fb0adcaee8d5042e18d775a3620c8e78d75f39d56c19e`. The metadata records the raw feature order, native CatBoost feature order, categorical columns, exact training parameters and prediction policy. The local model is the artifact to use in Phase 06 after authorization.

All 81 tests passed without the CSV or actual split manifest. The isolated environment retained all approved versions, passed the package consistency check, and matched 35 wheel hashes and 10,912 installed-file hashes. Pillow 13.0.0 retains the open CVE-2026-137940 finding. Risk acceptance applies to this isolated evaluation only. [Pillow security advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).

The holdout supports internal validation on one data snapshot. The profile key represents observed attributes, and the actual property identity is unknown. Currency and the price basis, asking amount or completed sale, remain unverified. The collection period and primary publisher are unverified. Dataset usage and redistribution rights are unresolved. The evaluation provides no evidence of external, temporal or market-value accuracy. [Data card](data_card.md).
