# ReversalWatch: Stock Price Reversal Prediction (Terminal Research Edition)

**CSS 486 Machine Learning · reproducible, offline, terminal-only undergraduate research project**

This research evaluates whether ten publicly available market indicators can help classify large upward and downward stock-price reversals in ten technology stocks. **No frontend, Streamlit, browser, server, port-forwarding, authentication, or API key is required.** All charts and tables are saved locally. The project uses **three main experiments**, **two supervised classifiers** (Logistic Regression and Random Forest), **PCA** for dimensionality reduction, and **K-Means** as supporting unsupervised analysis.

## START HERE — 3 steps for the grader

**Prerequisites:** 64-bit Python **3.11, 3.12, or 3.13**, Internet access *once* to install Python packages, and approximately 250 MB free disk space. After setup, **all experimental data are local**. Python 3.15 is not a verified target for this package. Open a terminal in the extracted repository directory.

### 1. Create a working environment (one command)

**Linux / macOS:**
```bash
bash scripts/setup.sh
```
**Windows PowerShell:**
```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```
This creates a project-local `.venv`, installs dependency versions from `requirements.txt`, and tests the imports. It does not require activating the environment.

### 2. Run EVERYTHING and validate it (one command)

**Linux / macOS:**
```bash
.venv/bin/python run.py verify --full
```
**Windows PowerShell:**
```powershell
.\.venv\Scripts\python.exe run.py verify --full
```
The single command **rebuilds the source-data panel, runs all three experiments, generates every plot, checks all saved models/CSV/PNG/PDF files, and runs the entire pytest suite**. Success ends with `FULL VERIFICATION PASSED.` Errors exit with a nonzero return code. There are no separate manual tests to run.

### 3. Open the results

- **Figures:** `outputs/figures/` — **21 figures**, saved as PNG *and* PDF (42 files).
- **Tables:** `outputs/tables/` — model comparison, ablation, PCA, K-Means, overfitting and yearly/stock analysis as CSV.
- **Auto-written research summary:** `outputs/reports/RESULTS_SUMMARY.md`.
- **Figure descriptions:** `outputs/tables/FIGURE_MANIFEST.csv`.
- **Models:** `artifacts/models/` — 16 supervised models (2 models × 2 directions × 4 horizons); `artifacts/supplementary_models/` contains four PCA variants and a fitted K-Means analysis pipeline.

## How to run parts separately

These commands use `python` if the virtual environment is active; otherwise substitute `.venv/bin/python` on Linux/macOS or `.\.venv\Scripts\python.exe` on Windows.

| Action | Command | Result |
|---|---|---|
| Full research pipeline (without pytest) | `python run.py all` | Rebuild dataset, experiments 1–3, figures, reports |
| Rebuild the ten-feature data | `python run.py data` | `data/processed/panel.csv` and data manifest |
| **Exp 1** — Supervised comparison | `python run.py exp1` | Model metrics, predictions, saved models |
| **Exp 2** — Public-data ablation, PCA, K-Means | `python run.py exp2` | Feature comparison, PCA and cluster tables |
| **Exp 3** — Generalization and overfitting | `python run.py exp3` | Split-score gaps, tree complexity and per-stock/year metrics; run Exp 1 first |
| Regenerate every graph without retraining | `python run.py figures` | 42 PNG/PDF files from computed tables; requires Exp 1–3 outputs |
| Run only automated unit/integration checks | `python run.py verify` | pytest suite; requires included artifacts |
| Recreate and verify absolutely everything | `python run.py verify --full` | **Recommended single grader command** |
| View help | `python run.py --help` | CLI options |

**Recommended individual graphs:**

- Classification strength: `outputs/figures/exp1_ap_horizons.png`.
- Precision-recall curves: `exp1_precision_recall_up_30.png`, `exp1_precision_recall_down_30.png`.
- Confusion matrices: `exp1_confusion_up_30.png`, `exp1_confusion_down_30.png`.
- Public-information ablation: `exp2_feature_ablation.png`.
- PCA effect and variance: `exp2_pca_performance.png`, `exp2_pca_variance.png`.
- K-Means clusters: `exp2_kmeans_pca_scatter.png`.
- Overfitting: `exp3_train_validation_test.png`, `exp3_forest_complexity.png`.

Run `python run.py figures` to reproduce **all** named plots. Each also has a PDF version for direct insertion in the ACM paper. Use the figure manifest for additional filenames and explanatory captions.

## What is a reversal?

The 20-trading-day *prior* adjusted-price movement must be **at least +5% or at most −5%**. Within the *next* H trading sessions, a reversal is labeled `1` if price moves by **at least 8% in the opposite direction** from the prediction-date adjusted close. The four H windows are 10, 20, 30, 60. No eligible trend or incomplete H windows → no label. These thresholds were selected as consistent operational research definitions, not proven economic constants.

The classifier predicts the **probability of a qualifying event occurring in a specified horizon**, not the future price, the timing of a move, short interest, or trading profitability.

## The three experiments

1. **Supervised classification:** Logistic Regression vs Random Forest; four horizons × both reversal directions; complete classification metrics and baselines.
2. **Public-data ablation and PCA:** stock-only vs +SPY/QQQ vs +VIX, plus original features vs five PCA components; K-Means cluster analysis is descriptive support inside this experiment, **not a fourth predictive model**.
3. **Overfitting and generalization:** training/validation/test performance, forest complexity (shallow / moderate / unconstrained), results by stock and calendar year, with leakage-safe preprocessing.

## Reproduction and experimental integrity

- Source data: `data/raw/` (original provided stock, ETF and VIX CSV snapshots; plus unused historical Fama–French factor files).
- A single consolidated `data/processed/panel.csv` is **generated** from raw data, never used as a replacement for missing originals.
- Time split: train **2018–2022**, validation **2023–2024**, hold-out test **2025–2026**. Purge observations whose *future target window* crosses a split boundary. Do not shuffle adjacent stock dates.
- Model and threshold selection occurs on training/validation periods only. Test data is not used to select parameters. Missing feature values are imputed using training-only medians. PCA and K-Means are fitted on training inputs only. Fixed random seed: **42**.
- `data/processed/data_manifest.json` stores original source-file SHA-256 checksums. Every major result in the final paper should come from regenerated `outputs/` files.
- Full methodology, equations and cautionary notes: `docs/METHODOLOGY.md`.
- Dataset sources, VIX/Fama–French treatment, and excluded large SEC archives: `docs/DATA_SOURCES.md`.
- Suggested ACM paper structure and references: `docs/PAPER_GUIDE.md`, `docs/REFERENCES.bib`.

## Submitted package structure

```text
run.py                          # Unified CLI
reversalwatch/                  # Five small, documented Python modules
  data.py                       # Clean, engineer, label, purge
  models.py                     # LR, RF, metrics, chronological validation
  experiments.py                # Ablation, PCA, K-Means, generalization
  plots.py                      # Headless Matplotlib plots
  report.py                     # Auto-generated written results
scripts/setup.sh, setup.ps1     # Automatic local environment setup
scripts/verify_all.sh/.ps1     # Optional one-command wrappers
requirements.txt               # Versions used in completed verification
README.md                       # This file
LICENSE                         # MIT license for project code
data/raw/                       # Original required CSV snapshots
data/processed/                 # Regenerated CSV/manifest
artifacts/models/              # Rebuildable trusted model files
outputs/figures/               # Research PNG/PDF figures
outputs/tables/                # Complete numeric comparisons
outputs/reports/               # Computed findings
tests/                         # 100+ automated pytest tests
docs/                          # Source, methodology, paper, troubleshooting, screenshots
```

There are **no ZIPs nested inside this repository**. The single outer ZIP is a course-submission / repository-transfer artifact. The existing Git repo's `.git` directory should remain intact when replacing its tracked contents. See `docs/REPOSITORY_REPLACEMENT.md` for the high-level safety policy; step-by-step terminal commands should be followed one at a time.

## Screenshot walkthrough

The file `docs/screenshots/verification_terminal.png` contains a captured example of the **real** project verification command and its successful output, for the professor's requested illustrated readme. No screenshots of a browser are necessary because this project has no UI. The standard sequence shown is environment setup → `verify --full` → output generation. Screen appearance varies between operating systems.

![Captured output of the successful one-command full project verification](docs/screenshots/verification_terminal.png)

## Troubleshooting

See **`docs/TROUBLESHOOTING.md`** for Python versions, dependency problems, missing source files, operating-system paths, unsupported joblib files, and headless plotting. The setup script never downloads market data or asks for credentials.

## Academic and financial limitations

The ten chosen companies are not a random sample of the market. Nearby dated observations share overlapping forecast windows; multiple correct stock-date flags are *not* independent trades. No slippage, execution cost, borrowing fee, position constraints, trading rules, or economic returns are simulated. VIX and public returns **do not reveal actual hedge-fund positions**. This project is research/education, not financial advice.

**AI assistance acknowledgement:** AI tools contributed to code organization, implementation, tests, and documentation. The project author should review and understand the entire codebase, verify results, and follow the course policy for acknowledging tool use in the final submission.
