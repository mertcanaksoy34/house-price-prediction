# Frozen split manifest

The Phase 05B candidate uses the exact Phase 02 development and holdout assignments and all five approved development folds. The historical scikit-learn 1.7.1 environment exports the manifest from the approved CSV. It verifies the split fingerprint and every prepared row against the earlier approved preflight snapshot before writing the file.

The manifest lives at `.phase02-local/frozen_split/group-holdout-v1.json`. It contains group-level assignments and includes data-derived group IDs. Keep it and all private verification arrays in ignored local storage. Share the aggregate receipt and file SHA-256 for review.

## Schema and verification

The version 1 envelope contains `schema_version`, `split_id` and `protocol`. The protocol has seven fields.

| Field | Meaning |
| --- | --- |
| `data_sha256` | SHA-256 of the approved CSV bytes |
| `group_version` | Historical profile grouping version |
| `split_version` | Historical group split version |
| `seed` | Historical seed 42 |
| `holdout_fraction` | Historical fraction 0.20 |
| `holdout_groups` | Group IDs in the historical splitter order |
| `development_folds` | Lexicographically sorted pairs of group ID and validation fold numbered 1–5 |

The loader computes the split ID using the original compact, sorted-key JSON serialization of the protocol. It requires equality with the separately frozen Phase 02 split ID. The manifest file SHA-256 identifies the reviewed file bytes. The protocol fingerprint authenticates the exact ordered assignments against the previously approved ID.

The loader rejects malformed JSON, duplicate keys, duplicate and overlapping group entries, unknown or missing groups, wrong metadata and invalid folds. A locally rehashed manifest with changed assignments fails the pinned split ID check. Missing or invalid manifests stop the run. The candidate loader has no splitter fallback.

Both interpreters compare prepared row positions, unique export indexes, group identities, partition membership and every training and validation index with the historical preflight snapshot. The modeling interface contains only development features, folds, and when requested, development targets and group labels.

## Local reproduction

Run from the repository root in PowerShell. The approved Phase 05A review ZIP belongs next to the repository. The historical preflight row snapshot lives at `.phase02-local/phase05b/approved/local_split_rows.npz`. If that record has to be recreated, follow the approved preflight in the original environment and confirm the pinned split ID from the same CSV before exporting the manifest.

```powershell
$manifest = '.phase02-local/frozen_split/group-holdout-v1.json'
$archive = '../house-price-phase05a-review.zip'
$work = '.phase02-local/phase05b-resolution'
$oldPython = '.\.venv-phase05a\Scripts\python.exe'
$newPython = '.\.venv-phase05b-candidate\Scripts\python.exe'
$common = @('--manifest', $manifest, '--archive', $archive, '--work', $work)
& $oldPython -B -m src.frozen_split_preflight export --environment approved @common
& $oldPython -B -m src.frozen_split_preflight split --environment approved @common
& $newPython -B -m src.frozen_split_preflight split --environment candidate @common
& $newPython -B -m src.frozen_split_preflight compare-split @common
```

For a fresh verification, choose a new ignored work path and reuse the verified original manifest. Run `preprocess` in each interpreter using its explicit environment name, then run `compare-preprocessing`. After both gates pass, run `replay` in each interpreter and `compare-models` in the candidate interpreter. The two comparisons use the previously frozen tolerances. The workflow trains the four archived configurations on development folds and has no holdout evaluation stage.

`python -B -m unittest discover -s tests` uses synthetic fixtures for manifest tests and runs without the CSV or real manifest.

## Initial manifest validation findings

The split gate passed. Both environments reproduced the original split ID and all 43,566 row assignments, including the ordered training and validation indexes in each fold.

During the initial manifest validation, the preprocessing gate stopped the replay. The linear pipeline's `StandardScaler.n_samples_seen_` has the same scalar value in every fold and is `int64` in scikit-learn 1.7.1 and `float64` in 1.10.0. All 147 other feature arrays matched exactly, including the scaler means, variances and scales, categorical vocabularies and CSR arrays. The dense signatures, synthetic checks and all three development target transformation arrays also matched exactly. A complete, unweighted synthetic input reproduced the sample-count type change. The original comparator requires matching dtypes before applying floating-point tolerances.

The initial run stopped before model replay. The resolved preflight accepted the int64–float64 difference only for the five unweighted sample counters, with exact scalar shape and integer counts. The other checks and tolerances stayed in force. Preprocessing and all four model comparisons subsequently passed. [Resolved environment proposal](../config/final_candidate_environment_proposal_v2.json) · [Final holdout evaluation](final_holdout_evaluation.md).
