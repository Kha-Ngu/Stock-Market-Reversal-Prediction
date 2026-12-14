# Stock Reversal Predictor ML Project - ReversalWatch

**Predicting stock-price reversals using public market data**

ReversalWatch studies whether historical stock prices, trading volume, and public market indicators can help identify large price reversals in ten technology stocks. It compares **Logistic Regression** and **Random Forest**, uses **Principal Component Analysis (PCA)** to reduce features, and uses **K-Means** to group similar market observations.

The project has **three experiments**, **ten input features**, and **four prediction windows** (10, 20, 30, and 60 trading days). It runs entirely from a terminal and saves tables and charts to files. No website, API key, or database is needed.

## Contents

- [Requirements](#requirements)
- [Setup](#setup)
- [Commands](#commands)
- [Experiments and results](#experiments-and-results)
- [Datasets](#datasets)
- [Outputs and project structure](#outputs-and-project-structure)
- [Troubleshooting](#troubleshooting)
- [References and license](#references-and-license)

## Requirements

| Item | Requirement |
|---|---|
| Python | **Python 3.12 (64-bit) is strongly recommended.** It was used for fully verified runs on Windows and the UWB Linux server (Python 3.12.16). Python 3.11 or 3.13 may also work but have not been fully verified on every operating system. The school server's default Python 3.15.2 is not supported by this setup. |
| Operating system | **Recommended: UWB Linux remote server**. Windows 10/11 and macOS are also supported setup options. |
| Python packages | NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, Matplotlib 3.10.8, joblib 1.5.3, pytest 9.0.2 |

Python does not need to be compiled. The setup scripts create an isolated `.venv` environment and install all packages from `requirements.txt`. **All required historical datasets are included** in the submitted project ZIP under `data`.

## Setup

**Recommended: Use the UWB Linux machine / remote server.** The Linux steps below was successfully tested on the school server with Python 3.12.16. It rebuilt all three experiments and generated figures and passed all **104 automated tests**. The Windows and macOS instructions are available for local runs.

Transfer and extract the project ZIP on the machine where you will run the program. Run project commands from the extracted folder containing `run.py` (not from its parent directory). 

### Linux — Bash (recommended: school Linux machine / remote server)

Use this section when running the project on a **UWB Linux server** (for example, through VS Code Remote SSH). You do not need administrator (`sudo`) privileges, Git, or a system-wide Python installation. 

**1. Transfer and extract the project ZIP, then open the project folder.** 

Copy the ZIP or its extracted contents to the school server. Make sure `run.py`, `requirements.txt`, `scripts/`, and `data/` are directly inside the project folder—not inside an additional nested folder.

<table>
  <tr>
    <td>
      <img src="docs\screenshots\img1.png" alt="Linux setup output" width="200">
    </td>
  </tr>
</table>

Open a Linux terminal in that folder. Replace the example path below with the actual location of the extracted project:

```bash
cd ~/ReversalWatch-Linux-Test
pwd
test -f run.py && echo "Project folder OK"
```

Expected: the absolute folder path followed by **`Project folder OK`**.

**2. Check the available Python version.**

```bash
python3 --version
python3.12 --version
command -v python3.12
```

If `python3 --version` returns `Python 3.15.2`, and `python3.12` returns `command not found`, move to **Step 3**. If `python3.12` already reports `Python 3.12.x`, **skip Step 3.** Do not use Python 3.15 to run the project.

**3. Install Python 3.12 using [uv]** (https://docs.astral.sh/uv/getting-started/installation/). Paste the following command in terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Expected: `everything's installed!`, usually with the `uv` executable placed in `~/.local/bin`.

<table>
  <tr>
    <td>
      <img src="docs\screenshots\img2.png" alt="Linux setup output" width="600">
    </td>
  </tr>
</table>

Then install Python 3.12:

```bash
~/.local/bin/uv python install 3.12
```

Expected: a message such as `Installed Python 3.12.16`.

<table>
  <tr>
    <td>
      <img src="docs\screenshots\img3.png" alt="Linux setup output" width="500">
    </td>
  </tr>
</table>

Check that the shell can find the newly installed Python:

```bash
python3.12 --version
command -v python3.12
```

Expected: `Python 3.12.x` and a path similar to `~/.local/bin/python3.12`. If `python3.12` is still not found in the current terminal after installation, run `export PATH="$HOME/.local/bin:$PATH"` and repeat these two checks (or open a new terminal).

<table>
  <tr>
    <td>
      <img src="docs\screenshots\img4.png" alt="Linux setup output" width="400">
    </td>
  </tr>
</table>

**4. Create the environment and install all Python packages using the project setup script.** 

**Do not manually create `.venv`**; the provided script handles that for you.

```bash
bash scripts/setup.sh
```
Many downloads will appear:

<table>
  <tr>
    <td>
      <img src="docs\screenshots\img5.png" alt="Linux setup output" width="500">
    </td>
  </tr>
</table>

Expected: package installation completes, followed by:

```text
Setup OK: core imports succeeded
Environment installed.
```

The script installs the packages from `requirements.txt` into the project-local `.venv` environment. You do not need to activate it manually.

**5. Check the Python environment and installed packages.**

```bash
.venv/bin/python --version
.venv/bin/python -m pip check
```

Expected:

```text
Python 3.12.x
No broken requirements found.
```

**6. Rebuild all experiments and run all automated tests.**

```bash
.venv/bin/python run.py verify --full
```

This reconstructs the dataset from the included raw files, runs all three experiments, regenerates the figures and tables, audits the saved outputs, and runs pytest. There should be **21 figures** saved as **42 PNG/PDF files** and **104 passed tests**.

The final lines should include:

```text
Artifact audit PASSED
104 passed in ...s
FULL VERIFICATION PASSED.
```
<table>
  <tr>
    <td>
      <img src="docs\screenshots\img6.png" alt="Linux setup output" width="1000">
    </td>
  </tr>
</table>

The time will vary by machine. **`FULL VERIFICATION PASSED.`** is the confirmation that the complete reproduction succeeded.

**7. Inspect a generated figure.**

```bash
ls outputs/figures/*.png | head
xdg-open outputs/figures/exp1_ap_horizons.png
```

The first command lists saved PNG figures. Expand `outputs/figures/` in Explorer and open `exp1_ap_horizons.png` or `exp1_ap_horizons.pdf` directly. Figures are in `outputs/figures/`, tables in `outputs/tables/`, and the results summary in `outputs/reports/RESULTS_SUMMARY.md`.

---

### Windows — PowerShell

**1. Open the extracted project folder.** In VS Code, select **File → Open Folder**, choose the folder containing `run.py`, and open **Terminal → New Terminal** (PowerShell). Check the location:

```powershell
Get-Location
Test-Path .\run.py
```

Expected: `True` from the second command.

**2. Check Python.** If Python is not installed, get it from [python.org](https://www.python.org/downloads/), then reopen PowerShell:

```powershell
Get-Command python, py -ErrorAction SilentlyContinue | Select-Object Name, Source
```

The setup script can find common Windows Python installations even if `py` is unavailable.

**3. Create the environment and install packages.**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

Expected: `Setup OK` and `Setup complete`. This installs packages **inside `.venv` only**.

**4. Check the environment.**

```powershell
& .\.venv\Scripts\python.exe --version
& .\.venv\Scripts\python.exe -m pip check
```

Expected: the environment's Python version and `No broken requirements found.`

**5. Rebuild all results and run all tests.**

```powershell
& .\.venv\Scripts\python.exe run.py verify --full
```

Expected: `Artifact audit PASSED`, passing tests, and `FULL VERIFICATION PASSED.`

**6. Open a generated chart.**

```powershell
Get-ChildItem .\outputs\figures\*.png | Select-Object -First 10 Name
Invoke-Item .\outputs\figures\exp1_ap_horizons.png
```

Figures are saved in `outputs/figures/`; tables are in `outputs/tables/`.

### macOS — Terminal

**1. Extract the project ZIP.** Open Terminal and change to the extracted folder containing `run.py`. Replace the example path with the actual folder location:

```bash
cd "/path/to/extracted/Stock-Market-Reversal-Prediction"
pwd
test -f run.py && echo "Project folder OK"
```

Expected: `Project folder OK`. You can drag the folder from Finder into Terminal to enter its path.

**2. Check Python.** If Python is missing, install it from [python.org](https://www.python.org/downloads/macos/):

```bash
python3.12 --version
uname -m
```

If `python3.12` is unavailable, check `python3 --version`. `uname -m` shows `arm64` or `x86_64`.

**3. Create the environment and install packages.**

```bash
bash scripts/setup.sh
```

Expected: `Setup OK: core imports succeeded` and `Environment installed`.

**4. Check the environment.**

```bash
.venv/bin/python --version
.venv/bin/python -m pip check
```

Expected: the environment's Python version and `No broken requirements found.`

**5. Rebuild all results and run all tests.**

```bash
.venv/bin/python run.py verify --full
```

Expected: `Artifact audit PASSED`, passing tests, and `FULL VERIFICATION PASSED.`

**6. Open a generated chart.**

```bash
ls outputs/figures/*.png | head
open outputs/figures/exp1_ap_horizons.png
```

## Commands

All commands must be run from the project's root directory, which contains `run.py`. Complete the environment setup instructions above before running these commands.

### Reproducing All Results

The recommended method is to rebuild the entire project and run its automated tests using a single command.

**Linux (school server) / macOS:**

```bash
.venv/bin/python run.py verify --full
```

**Windows (PowerShell):**

```powershell
& .\.venv\Scripts\python.exe run.py verify --full
```

This command automatically:

1. Reconstructs the processed dataset from the included original CSV files.
2. Runs all three machine learning experiments.
3. Trains and saves the required models.
4. Regenerates the results tables and research figures.
5. Checks that the expected output files were created.
6. Executes the automated test suite.

A successful run ends with output similar to:

```text
Artifact audit PASSED
104 passed in ...s
FULL VERIFICATION PASSED.
```

The exact execution time will vary by machine. `FULL VERIFICATION PASSED.` confirms that the full reproduction and verification process completed successfully.

### Running Individual Components

The following commands allow individual parts of the project to be reproduced without rerunning the entire pipeline.

| Action | Linux / macOS | Windows PowerShell |
|---|---|---|
| Rebuild all results without tests | `.venv/bin/python run.py all` | `& .\.venv\Scripts\python.exe run.py all` |
| Reconstruct the processed dataset | `.venv/bin/python run.py data` | `& .\.venv\Scripts\python.exe run.py data` |
| Experiment 1: Model comparison | `.venv/bin/python run.py exp1` | `& .\.venv\Scripts\python.exe run.py exp1` |
| Experiment 2: Feature analysis, PCA, and K-Means | `.venv/bin/python run.py exp2` | `& .\.venv\Scripts\python.exe run.py exp2` |
| Experiment 3: Overfitting and generalization | `.venv/bin/python run.py exp3` | `& .\.venv\Scripts\python.exe run.py exp3` |
| Regenerate figures and results summary | `.venv/bin/python run.py figures` | `& .\.venv\Scripts\python.exe run.py figures` |
| Run automated tests | `.venv/bin/python run.py verify` | `& .\.venv\Scripts\python.exe run.py verify` |
| Display command help | `.venv/bin/python run.py --help` | `& .\.venv\Scripts\python.exe run.py --help` |

**Important:** Individual experiments require the processed dataset to exist. Experiment 3 also depends on Experiment 1's results, and figure generation requires the experiment output tables. For a fresh installation, use `verify --full` to ensure every dependency is generated in the correct order.

### Generated Results

All results are saved automatically to the following directories:

| Directory | Contents |
|---|---|
| `data/processed/` | Reconstructed dataset and related metadata |
| `artifacts/models/` | Trained supervised learning models |
| `artifacts/supplementary_models/` | PCA and K-Means models |
| `outputs/tables/` | Experiment results, evaluation metrics, and predictions |
| `outputs/figures/` | Generated research figures in PNG and PDF formats |
| `outputs/reports/RESULTS_SUMMARY.md` | Automatically generated results summary |

The complete pipeline produces **21 research figures**, each saved in PNG and PDF formats, alongside the experiment tables and saved models.

To view a figure in VS Code, navigate to `outputs/figures/` in the Explorer and open the desired PNG or PDF file.

All required input datasets are included in `data/raw/`. No external API keys, database connections, or additional dataset downloads are required to reproduce the results.


## Experiments and results

### Experiment 1 — Supervised model comparison

Compare **Logistic Regression** (a linear probability classifier) with **Random Forest** (an ensemble of decision trees) for both reversal directions and all four forecast windows.

Report **accuracy, precision, recall, F1, ROC AUC, average precision (AP), Brier score, and confusion matrices**. The no-skill AP reference is the fraction of eligible observations that reversed. AP measures how well predictions rank reversal events; it is **not** classification accuracy.

### Experiment 2 — Public market indicators, PCA, and K-Means

Compare models trained on the **same observations** using three input sets: six stock-specific indicators; those six plus SPY and QQQ momentum; and all ten, including VIX and its five-day change. This measures whether wider market information helps beyond the stock's own price and volume.

**PCA** reduces ten features to five components; their effect on model performance is evaluated. **K-Means** groups observations with similar market characteristics. Cluster sizes and reversal frequencies are reported; K-Means does not directly predict reversals.

### Experiment 3 — Overfitting and generalization

Compare training, validation, and test performance and evaluate Random Forest settings with different tree complexity. Large differences between training and later-period results may indicate **overfitting**. Results by stock and test year show whether performance is concentrated in particular companies or periods.

### Example: 30-trading-day results

These are historical test results and can be regenerated from the included datasets.

| Reversal | Classifier | Test AP | Event-rate baseline | Test F1 |
|---|---|---:|---:|---:|
| Upward | Logistic Regression | 0.763 | 0.553 | 0.710 |
| Upward | Random Forest | 0.734 | 0.553 | 0.713 |
| Downward | Logistic Regression | 0.523 | 0.390 | 0.574 |
| Downward | Random Forest | 0.515 | 0.390 | 0.558 |

Full results are in [`outputs/tables/exp1_model_metrics.csv`](outputs/tables/exp1_model_metrics.csv), [`exp2_ablation_pca.csv`](outputs/tables/exp2_ablation_pca.csv), and [`exp3_generalization_gaps.csv`](outputs/tables/exp3_generalization_gaps.csv).

## Datasets

**All required datasets are included in the project ZIP**, so no external data downloads are needed to reproduce the results. The original CSV files are not changed by the pipeline.

| Dataset | Included file/folder | Purpose |
|---|---|---|
| Ten technology stocks | [`data/raw/stocks/`](data/raw/stocks/) — `AAPL`, `AMD`, `AMZN`, `AVGO`, `GOOG`, `INTC`, `META`, `MSFT`, `NVDA`, `TSLA` (`.csv`) | Prices, trading volume, reversal labels |
| S&P 500 ETF | [`data/raw/benchmarks/SPY.csv`](data/raw/benchmarks/SPY.csv) | Broad-market momentum |
| Nasdaq-100 ETF | [`data/raw/benchmarks/QQQ.csv`](data/raw/benchmarks/QQQ.csv) | Technology-heavy market momentum |
| Dow Jones ETF | [`data/raw/benchmarks/DIA.csv`](data/raw/benchmarks/DIA.csv) | Reference dataset; not a model input |
| VIX | [`data/raw/market/VIXCLS.csv`](data/raw/market/VIXCLS.csv) | Expected market volatility |
| Short-term reversal factor | [`data/raw/supplementary/F-F_ST_Reversal_Factor_daily.csv`](data/raw/supplementary/F-F_ST_Reversal_Factor_daily.csv) | Supplementary research data |
| Long-term reversal factor | [`data/raw/supplementary/F-F_LT_Reversal_Factor_Daily.csv`](data/raw/supplementary/F-F_LT_Reversal_Factor_Daily.csv) | Supplementary research data |
| Momentum factor | [`data/raw/supplementary/F-F_Momentum_Factor_daily.csv`](data/raw/supplementary/F-F_Momentum_Factor_daily.csv) | Supplementary research data |

Stock histories cover **January 2, 2018–November 6, 2026**: 2,225 dates per stock, or **22,250 stock-day rows** before filtering. VIX ends November 5, 2026; missing VIX observations use the most recent available earlier value. The academic factor files are supplementary and **not classifier inputs**.

Public source references: [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS) and [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The included copies, not live downloads, are used for reproducible results. 

## Outputs and project structure

| Location | Contents |
|---|---|
| [`data/raw/`](data/raw/) | Original included CSV datasets |
| [`data/processed/`](data/processed/) | Ten-feature dataset and data manifest/checksums |
| [`artifacts/models/`](artifacts/models/) | 16 trained supervised models |
| [`artifacts/supplementary_models/`](artifacts/supplementary_models/) | Four PCA classifiers and one K-Means pipeline |
| [`outputs/figures/`](outputs/figures/) | 21 figures, each PNG and PDF (42 files) |
| [`outputs/tables/`](outputs/tables/) | Numerical results, predictions, and figure list |
| [`outputs/reports/RESULTS_SUMMARY.md`](outputs/reports/RESULTS_SUMMARY.md) | Generated results summary |
| `reversalwatch/` | Data preparation, models, experiments, plotting, and reporting source code |
| `scripts/` | Windows and macOS/Linux setup and verification helpers |
| `tests/` | Automated tests |

### Selected figures

| Subject | Saved figure |
|---|---|
| AP across forecast windows | [`exp1_ap_horizons.png`](outputs/figures/exp1_ap_horizons.png) |
| Upward/downward precision-recall | `exp1_precision_recall_up_30.png`, `exp1_precision_recall_down_30.png` |
| Confusion matrices | `exp1_confusion_up_30.png`, `exp1_confusion_down_30.png` |
| Market-data ablation | [`exp2_feature_ablation.png`](outputs/figures/exp2_feature_ablation.png) |
| PCA performance and variance | `exp2_pca_performance.png`, `exp2_pca_variance.png` |
| K-Means visualization | [`exp2_kmeans_pca_scatter.png`](outputs/figures/exp2_kmeans_pca_scatter.png) |
| Overfitting analysis | [`exp3_forest_complexity.png`](outputs/figures/exp3_forest_complexity.png) |

All figure names and captions are listed in [`outputs/tables/FIGURE_MANIFEST.csv`](outputs/tables/FIGURE_MANIFEST.csv).

## Troubleshooting

| Problem | Solution |
|---|---|
| `python3.12` not found on the school Linux server | Follow **Linux Setup, Step 3** to install uv and Python 3.12 in your user account. If Python is still not found afterward, use `export PATH="$HOME/.local/bin:$PATH"` or open a new terminal. |
| `python` missing on Windows or macOS | Install Python 3.12 from [python.org](https://www.python.org/downloads/) and reopen the terminal. `py` is optional on Windows. |
| Setup reports an unsupported Python version (such as 3.15) | Use Python 3.12 as shown in the Linux setup above; rename or remove only `.venv` if it was created using an unsupported version, then rerun `bash scripts/setup.sh`. |
| Linux `venv` / `ensurepip` missing | Install the virtual-environment package matching the selected Python version (for example, `python3.12-venv` on Ubuntu when using 3.12). |
| Package installation fails | Check internet access, Python version, and available package builds, then rerun setup. Restricted networks may require proxy settings. |
| PowerShell activation is blocked | Activation is not needed; run `.venv\Scripts\python.exe` directly as shown above. |
| Package import error | Verify the `.venv` Python and rerun setup. Avoid mixing global and project packages. |
| Windows joblib CPU-count warning | Usually harmless; joblib falls back to logical cores. Check the final verification result. |
| `run.py` not found | Open the folder containing `run.py` and run commands there. |
| Missing panel, models, tables, or figures | Run `verify --full` to regenerate all outputs from the included CSVs. |
| `xdg-open` does not display a chart over Remote SSH | In VS Code Explorer, open the generated PNG or PDF directly from `outputs/figures/`. The command-line verification remains valid. |
| Saved model cannot load | Regenerate with `verify --full` using the pinned packages. Only load trusted model files. |
| Test fails | Read the first reported error, correct the cause, and rerun `verify --full`. |

## References and license

Related research: Breiman, *Random Forests* (2001); Jegadeesh and Titman, *Returns to Buying Winners and Selling Losers* (1993); Daniel and Moskowitz, *Momentum Crashes* (2016); Pedregosa et al., *Scikit-learn: Machine Learning in Python* (2011). Formal BibTeX entries are included in `docs/REFERENCES.bib`.

This is a historical research project, **not a trading system**. It does not reveal private institutional positions or guarantee future results. Source code is covered by [`LICENSE`](LICENSE); historical datasets remain subject to their original providers' terms.
