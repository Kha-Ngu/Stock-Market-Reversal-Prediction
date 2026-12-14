# Automated testing and grading

## One command to verify EVERYTHING

From the project directory after running setup:

```bash
.venv/bin/python run.py verify --full
```

PowerShell equivalent:

```powershell
.\.venv\Scripts\python.exe run.py verify --full
```

This command is self-contained: it rebuilds the 22,250-row panel, executes all three experiments, regenerates every CSV and PNG/PDF research artifact, audits artifact counts and PDF/PNG signatures, checks model persistence, and executes **104 pytest cases**. Nonzero exit codes indicate a failure. The last successful line is `FULL VERIFICATION PASSED.`

## Test coverage

| Module | Checks |
|---|---|
| `test_data.py` | All ten raw stock sources, ETF inputs, source schema failures, date ordering, source value validity, feature calculation against manual arithmetic, VIX parsing, no future influence on each of ten input features, exact reversal boundaries, incomplete labels, neutral rows, time purging for four horizons × both directions. |
| `test_models.py` | Correct LR and RF instantiation, three forest complexity settings, invalid model/setting handling, precision/recall/F1/AP/ROC behavior, confusion counts, probabilities and cutoffs. |
| `test_experiments.py` | Matched feature sets, PCA variance ratios, deterministic K-Means grouping, cluster profiles, training-validation gaps, forest complexity, per-stock and per-year audit rows, fitted unsupervised/PCA supporting model artifacts. |
| `test_artifacts.py` | Reload **all 16 saved supervised models**, predict valid probabilities, reconcile every prediction file and confusion-matrix count against test metrics, source SHA-256 hashes, check all figure PNG and PDF signatures, verify report generation. |
| `test_plot_smoke.py` | Smoke test of the noninteractive plotting system and invalid random-forest configuration. |

All tests run automatically; do not manually run 104 commands. `python run.py verify` provides a quick repeat test if all artifacts already exist. `python -m pytest -q tests/test_data.py` is optional for targeted debugging only.

## Distinguish validation from testing

A passing software test suite does not imply model predictions are accurate, profitable, or generalize outside the data. Software tests verify that calculations, leakage safeguards, outputs, and code paths behave as intended. The **scientific** evaluation is in Experiment 3 and the held-out metrics. For honest scientific interpretation, report false alarms and changes in event prevalence as well as average precision.

## Expected generated deliverables

- `outputs/tables/exp1_model_metrics.csv`: 48 rows = 2 classifiers × 2 directions × 4 horizons × 3 data splits.
- `outputs/tables/exp1_test_predictions.csv`: actual label, predicted probability, threshold, prediction, stock and date.
- `outputs/tables/exp2_ablation_pca.csv`: two models × two directions × 4 feature variants × 3 splits.
- `outputs/tables/exp2_kmeans_*`: silhouette, cluster profiles and held-out cluster assignments.
- `outputs/tables/exp3_*`: generalization gaps, complexity and stock/year results.
- `outputs/tables/FIGURE_MANIFEST.csv`: 21 figures and captions, each rendered as PNG and PDF.
- `artifacts/models/`: 16 supervised model files.
- `artifacts/supplementary_models/`: four PCA predictive variants and one K-Means pipeline.
- `outputs/reports/RESULTS_SUMMARY.md`: experimental summary regenerated from the actual numerical tables.
