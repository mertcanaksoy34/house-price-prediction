# Phase 05B final evaluation plan with the frozen manifest

This plan uses the [frozen manifest contract](frozen_split_manifest.md) and the metrics, segments and interpretation defined in the [original evaluation plan](phase05b_evaluation_plan.md). Its approval is a separate decision after independent review of the completed development preflight.

## Approve the evaluation inputs

Record authorization for the frozen CatBoost trial #11 candidate, the resolved environment proposal fingerprint, the verified interpreter and package inventory, and the historical and added source fingerprints. Verify the original CSV hash, local manifest file hash and the split ID recomputed from its payload. Check the exact historical partition and development fold assignments and their row and group counts. Stop if any check fails. Obtain explicit acceptance of the open Pillow risk for this isolated workflow using the verified CSV. Reassess the advisory before opening the holdout. Production deployment requires its own review.

## Fit on development

Fit CatBoost with the frozen constructor and original-price target using all 34,634 development rows and 17,366 groups. Use the approved feature order, categorical normalization and prediction policy. Fit the global and geographic median baselines from the same development targets. Use the approved geographic hierarchy and minimum five distinct training profile groups per segment.

## Evaluate once after authorization

Use the same manifest to assemble the locked 8,932 holdout rows and 4,342 groups. Apply development-fitted transformations and generate aligned predictions for the candidate and both baselines. Freeze all three prediction vectors before accessing holdout targets for metrics. Apply the approved finite-prediction and negative-clipping rules. Report all frozen original-price and log diagnostics and count any clipped predictions.

Report row and distinct profile group support for every segment. Use the frozen city, property type, price, area, seen and unseen city–location and profile-size diagnostics. Use N/A for R² where the actual target is constant or a segment contains one row. Publish aggregate results only.

Preserve the outcome and run record if the evaluation fails or is interrupted. An independent decision is required before any retry. Model selection, hyperparameters, seed, split and decision rules stay fixed after opening holdout targets. The evaluation supports conclusions about unseen observed profiles in this snapshot. Geographic or temporal generalization needs separate evidence.
