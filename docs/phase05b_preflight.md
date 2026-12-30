# Phase 05B environment preflight

## Scope

This preflight proposes a Windows x86-64 environment for the [frozen CatBoost candidate](../config/final_candidate.json). Its model family, original-price target, effective constructor parameters, feature contract and prediction policy come from the approved Phase 05A artifact. The holdout is reserved. No new tuning, final model artifact or holdout score is produced here.

The [candidate requirements](../requirements-phase05b-candidate.txt) are a standalone list. They preserve the model libraries and their compatible numerical dependencies while testing a newer interpreter and a supported scikit-learn. The Phase 05A environment and requirements remain available for historical replay.

## Security and package choices

| Item | Approved Phase 05A | Proposed environment | Reason |
| --- | --- | --- | --- |
| CPython | 3.13.7 | 3.13.18, Astral Python Build Standalone | Apply the newer 3.13 security patch level with a workspace-local Windows build. Python.org publishes 3.13.18 as a source-only release. |
| scikit-learn | 1.7.1 | 1.10.0 | Restore upstream security support. Verify exact group assignments and pipeline outputs before considering the upgrade. |
| Model and numeric libraries | CatBoost 1.2.10, XGBoost CPU 3.3.0, NumPy 2.2.6, pandas 2.3.1, SciPy 1.18.1 | Same pins | Preserve the model and numerical stack used for the approved candidate. |
| Pillow | 13.0.0 | 13.0.0 | CatBoost depends on Matplotlib, which requires Pillow. PyPI lists 13.0.0 as the latest release at the check time and the reviewed advisory lists no patched release. Keep the metadata-declared dependency and report the residual risk. |
| Notebook packages | Installed | Outside the candidate | The CLI evaluation uses the pinned runtime without Jupyter, ipykernel, nbformat or seaborn. Keep notebook rendering in a separate environment for trusted inputs. Optuna remains in the candidate to run the approved tests, without launching a study. |

Sources for the version and distribution choices are the [CPython release](https://www.python.org/downloads/release/python-31318/), [Astral managed Python documentation](https://docs.astral.sh/uv/guides/install-python/), [scikit-learn security policy](https://github.com/scikit-learn/scikit-learn/security/policy), [scikit-learn 1.10 release notes](https://scikit-learn.org/1.10/whats_new/v1.10.html), [Pillow release index](https://pypi.org/project/Pillow/), and [Pillow advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).

## Regression gates

1. Check the candidate, source, Phase 04 and Phase 05A configuration hashes against the approved artifacts.
2. Reconstruct the frozen split separately in each interpreter with the same source code, dataset and seed. Compare export indexes, profile groups, every partition membership and each development validation fold. Stop if membership changes. Holdout use in this step is limited to the frozen data eligibility and grouping rules and assignment verification.
3. Compare normalized development features, training-only category vocabularies, one-hot feature order, scaler state and both CSR branches. Use `1e-12` absolute and relative tolerances for floating preprocessing arrays. Compare dense float32 representations by hash and verify the XGBoost observed-zero behavior with synthetic inputs. Synthetic checks cover unknown categories, input validation and the target and prediction transformations.
4. Replay the four archived constructors on all five development folds. Compare pooled and fold metrics with the approved archive and the old environment. Apply the frozen relative tolerance of `1e-6`, price-unit absolute tolerance of `1` and dimensionless absolute tolerance of `1e-8`. Use the same ordering by pooled MAE.
5. Compare one unrounded original-price prediction per indexed development row. A row matches if its absolute difference is within `max(1, 1e-6 * max(abs(old), abs(proposed)))`. Require identical negative-prediction decisions. Report the exact-match count, maximum difference and out-of-tolerance count, and retain row-level arrays only in ignored local storage.

## Residual risk acceptance

- **Pillow CVE-2026-137940.** The moderate availability advisory remains open. The evaluation uses the approved CSV, no user-supplied image ingestion, and no ImageMath operations. Acceptance applies only to this isolated, trusted-input workflow. Keep untrusted images and notebooks out of the candidate. Reassess when an approved patched wheel is available and before enabling any image path. The presence of a declared dependency means a manual uninstall would break package consistency. [Reviewed advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).
- **Scan scope.** The exact-version PyPI advisory inventory covers published package matches. It does not cover all native libraries, operating-system patches or unpublished advisories. Record the selected interpreter build and package provenance, keep package consistency checks, and rerun the scan before final holdout authorization. Treat unfamiliar or unsupported packages as a separate lifecycle issue.
- **Environment ownership.** The updated interpreter and scikit-learn version are proposed for the evaluation. A passed parity report is evidence for independent approval. It does not promote the environment by itself. Use a separate authorization for inference or deployment and review which testing and plotting dependencies it needs.

## Addition to the Phase 05B evaluation plan

Review this document alongside the [approved evaluation plan](phase05b_evaluation_plan.md). Before opening the holdout, record independent approval of the candidate SHA-256, the environment proposal fingerprint and the approved source hashes. Recheck all three against the environment and inputs about to run. Require explicit acceptance of residual security risks.

Fit the candidate and the two baseline estimators using only the 34,634 development records and their targets. Freeze the complete, aligned holdout predictions for the candidate and both baselines before opening the holdout targets for metric calculation. Record row and distinct profile group support for each reported segment. The frozen configuration, seed, policy and evaluation rules remain fixed after the targets are seen. If the single evaluation fails or is interrupted, preserve the run status and its available audit record. Obtain an independent decision before any retry.

## Preflight outcome

The candidate environment is blocked. The dataset hash, all 43,566 eligible export rows, all 21,708 profile group assignments and development and holdout membership matched exactly. No profile group straddled the development and holdout partitions in either environment. All five fold sizes matched, but 26,338 of 34,634 development rows and 13,755 of 17,366 development groups moved to a different validation fold. Relabeling the five folds did not recover any more matches.

The approved split fingerprint is `group-holdout-v1-9d6d76f971fd588e3fe3cf55ef2b4130d676430ca401ce1bdc247c1d65874476`. The candidate probe produced `group-holdout-v1-b51ee49bb604e145889307d30af68d3e50e46af5dfcba9c0aee11bceaa3947cc`. The installed scikit-learn 1.7.1 and 1.10.0 implementations differ in how they sort equal-size groups for `GroupKFold`. The newer implementation requests stable sorting, a change first documented for 1.9. [scikit-learn release notes](https://scikit-learn.org/1.10/whats_new/v1.9.html).

The approved environment repeated the four archived model configurations on all five approved development folds. The candidate stopped before preprocessing the real development split or fitting any of the four models. Real feature parity, row-level OOF and clipping parity and candidate ranking remain unverified. A separate synthetic preprocessing check matched all eight arrays exactly and covered category normalization, feature order, numeric validation, XGBoost zeros versus missing values and target and prediction transformations. All 51 tests passed in a scratch checkout without the raw CSV. The candidate passed the package consistency check, and 35 wheel hashes and 10,912 installed file hashes were verified.

Independent review can authorize the use of a local, hash-verified manifest with the exact approved partition and fold assignments. Approval must precede any implementation or replay in the candidate environment. Real development preprocessing and all four OOF and clipping comparisons would then have to pass before the proposed environment could be reviewed for holdout use.
