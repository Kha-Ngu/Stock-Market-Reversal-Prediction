# Stock Reversal Predictor ML Project - ReversalWatch

**Predicting stock-price reversals using public market data**

ReversalWatch studies whether historical stock prices, trading volume, and public market indicators can help identify large price reversals in ten technology stocks. It compares **Logistic Regression** and **Random Forest** and tests whether reducing the input features using **Principal Component Analysis (PCA)** changes reversal predictions.

The project has **two experiments**, **six original input features** (reduced to three components in the PCA comparison), and one **30-trading-day prediction window**. It runs entirely from a terminal and saves tables and charts to files. No website, API key, or database is needed.

## Contents

- [Requirements](#requirements)
- [Setup](#setup)
- [Commands](#commands)
- [Experiments](#experiments)
- [Datasets](#datasets)
- [Outputs and project structure](#outputs-and-project-structure)
- [Troubleshooting](#troubleshooting)
- [References and license](#references-and-license)

## Requirements

| Item | Requirement |
|---|---|
| Python | **Python 3.12 (64-bit) is strongly recommended.** The setup scripts support Python 3.11, 3.12, and 3.13, but Python 3.12 is the recommended version for consistent results. The UWB Linux server's default Python 3.15.2 is not supported by this setup. |
| Operating system | **Recommended: UWB Linux remote server**. Windows 10/11 and macOS are also supported setup options. |
| Python packages | NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, Matplotlib 3.10.8, joblib 1.5.3, pytest 9.0.2 |

Python does not need to be compiled. The setup scripts create an isolated `.venv` environment and install all packages from `requirements.txt`. **All required historical datasets are included** in the project ZIP under `data`.

## Setup

**Recommended: Use the UWB Linux machine / remote server.** The setup workflow uses Python 3.12 and the same installation scripts as the earlier version. The updated PCA project has been verified on Windows: it rebuilt both experiments, generated all six figures, and passed all **10 automated tests**. The Windows and macOS instructions are also provided for local runs.

Transfer and extract the project ZIP on the machine where you will run the program. Run project commands from the extracted folder containing `run.py` (not from its parent directory). 

### Linux — Bash (recommended: school Linux machine / remote server)

Use this section when running the project on a **UWB Linux server** (for example, through VS Code Remote SSH). You do not need administrator (`sudo`) privileges, Git, or a system-wide Python installation. 

**1. Transfer and extract the project ZIP, then open the project folder.** 

Copy the ZIP or its extracted contents to the school server. The screenshots below illustrate the Linux setup workflow; exact version and output text may differ. Make sure `run.py`, `requirements.txt`, `scripts/`, and `data/` are directly inside the project folder—not inside an additional nested folder.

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

**3. Install Python 3.12 using [uv](https://docs.astral.sh/uv/getting-started/installation/).** Paste the following command in Terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Expected: `everything's installed!`, usually with the `uv` executable placed in `~/.local/bin`.

<table>
  <tr>
    <td>
      <img src="docs/screenshots/img2.png" alt="Linux setup output" width="600">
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
      <img src="docs/screenshots/img3.png" alt="Linux setup output" width="500">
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
      <img src="docs/screenshots/img4.png" alt="Linux setup output" width="400">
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
      <img src="docs/screenshots/img5.png" alt="Linux setup output" width="500">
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

**6. Rebuild both experiments and run all automated tests.**

```bash
.venv/bin/python run.py verify --full
```

This reconstructs the dataset from the included raw files, runs both experiments, regenerates the figures and tables, audits the saved outputs, and runs pytest. There should be **6 figures** saved as **12 PNG/PDF files**, with **10 passing tests**.

The final lines should include:

```text
Artifact audit PASSED
10 passed in ...s
FULL VERIFICATION PASSED.
```


The time will vary by machine. **`FULL VERIFICATION PASSED.`** is the confirmation that the complete reproduction succeeded.

**7. Inspect a generated figure.**

```bash
ls outputs/figures/*.png | head
xdg-open outputs/figures/exp1_model_comparison.png
```

The first command lists saved PNG figures. Expand `outputs/figures/` in Explorer and open `exp1_model_comparison.png` or `exp1_model_comparison.pdf` directly. Figures are in `outputs/figures/`, tables in `outputs/tables/`, and the results summary in `outputs/reports/RESULTS_SUMMARY.md`.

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

The unchanged Windows setup script uses the **`py` launcher**. When installing Python, select the launcher option so that the setup script can find Python 3.12.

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
Invoke-Item .\outputs\figures\exp1_model_comparison.png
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
open outputs/figures/exp1_model_comparison.png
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
2. Runs both machine learning experiments.
3. Trains and saves the required models.
4. Regenerates the results tables and research figures.
5. Checks that the expected output files were created.
6. Executes the automated test suite.

A successful run ends with output similar to:

```text
Artifact audit PASSED
10 passed in ...s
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
| Experiment 2: Original features versus PCA | `.venv/bin/python run.py exp2` | `& .\.venv\Scripts\python.exe run.py exp2` |
| Regenerate figures and results summary | `.venv/bin/python run.py figures` | `& .\.venv\Scripts\python.exe run.py figures` |
| Run automated tests | `.venv/bin/python run.py verify` | `& .\.venv\Scripts\python.exe run.py verify` |
| Display command help | `.venv/bin/python run.py --help` | `& .\.venv\Scripts\python.exe run.py --help` |

**Important:** Individual experiments require the processed dataset to exist, and figure generation requires the experiment output tables. For a fresh installation, use `verify --full` to ensure every dependency is generated in the correct order.

### Generated Results

All results are saved automatically to the following directories:

| Directory | Contents |
|---|---|
| `data/processed/` | Reconstructed dataset and related metadata |
| `artifacts/models/` | Trained supervised learning models |
| `outputs/tables/` | Experiment results, evaluation metrics, and predictions |
| `outputs/figures/` | Generated research figures in PNG and PDF formats |
| `outputs/reports/RESULTS_SUMMARY.md` | Automatically generated results summary |

The complete pipeline produces **6 research figures**, each saved in PNG and PDF formats, alongside the experiment tables and four saved models.

To view a figure in VS Code, navigate to `outputs/figures/` in the Explorer and open the desired PNG or PDF file.

All required input datasets are included in `data/raw/`. No external API keys, database connections, or additional dataset downloads are required to reproduce the results.


### Generated Results Summary

The project automatically generates a concise summary of its experimental results at `outputs/reports/RESULTS_SUMMARY.md`.

To regenerate this report, run:

```bash
.venv/bin/python run.py figures
```

This command reads the existing experiment results, regenerates the research figures, and updates `RESULTS_SUMMARY.md`.

## Experiments

The project predicts whether a stock moves at least **8% against its previous trend** within **30 trading days**, after an initial **5% rise or fall over the preceding 20 trading days**. Observations without the initial qualifying trend are excluded from the corresponding direction's analysis.

### Experiment 1 — Logistic Regression versus Random Forest

Compare two established supervised classifiers for **upward** and **downward** reversals using the same six original features. Report held-out average precision (AP), precision, recall, F1, and confusion-matrix counts. **AP measures ranking quality, not the percentage of correct predictions.** The event-rate baseline is the fraction of eligible observations that actually reversed.

### Experiment 2 — Does PCA improve reversal predictions?

Compare each classifier on the **same test dates** using either the **six original features** or **three principal components** produced by PCA. The original features are two stock returns, volume ratio, stock volatility, SPY momentum, and VIX. PCA combines the six features into three new inputs after standardization. The comparison uses the same training and test periods, so only the input representation changes. PCA may remove useful information, so better performance is not guaranteed.

The six original input features are:

| Feature | Description |
|---|---|
| `mom5` | Stock's adjusted-close return over 5 trading days |
| `mom20` | Stock's adjusted-close return over 20 trading days |
| `volume_ratio` | Today's volume divided by the average volume of the previous 20 sessions |
| `volatility20` | Standard deviation of daily stock returns over 20 sessions |
| `spy_mom20` | SPY adjusted-close return over 20 trading days |
| `vix` | Latest available VIX level from the included FRED series |

### Evaluation design

Models are trained using eligible observations from **2018–2024** and evaluated on held-out **2025–2026** data. Training observations whose 30-day future label windows extend into the test period are excluded. A fixed **0.5 probability threshold** is used for precision, recall, F1, and confusion matrices; there is no separate threshold-tuning stage. Imputation, scaling, and PCA are fitted using training data only. Multiple nearby stock-date observations can represent overlapping events; these are not independent trades.

Full results are in [`exp1_model_metrics.csv`](outputs/tables/exp1_model_metrics.csv), [`exp2_pca_comparison.csv`](outputs/tables/exp2_pca_comparison.csv), and the automatically generated [`RESULTS_SUMMARY.md`](outputs/reports/RESULTS_SUMMARY.md).

## Datasets

**All required datasets are included in the project ZIP**, so no external data downloads are needed to reproduce the results. The original CSV files are not changed by the pipeline.

| Dataset | Included file/folder | Purpose |
|---|---|---|
| Ten technology stocks | [`data/raw/stocks/`](data/raw/stocks/) — `AAPL`, `AMD`, `AMZN`, `AVGO`, `GOOG`, `INTC`, `META`, `MSFT`, `NVDA`, `TSLA` (`.csv`) | Prices, trading volume, reversal labels |
| S&P 500 ETF | [`data/raw/benchmarks/SPY.csv`](data/raw/benchmarks/SPY.csv) | Broad-market momentum |
| VIX | [`data/raw/market/VIXCLS.csv`](data/raw/market/VIXCLS.csv) | Expected market volatility |

Stock histories cover **January 2, 2018–November 6, 2026**: 2,225 dates per stock, or **22,250 stock-day rows** before filtering. VIX ends November 5, 2026; missing VIX observations use the most recent available earlier value. The stock and SPY CSVs are bundled historical OHLCV files; their precise original download source has not been independently verified.

Public source reference: [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS). The included copies, not live downloads, are used for reproducible results. 

## Outputs and project structure

| Location | Contents |
|---|---|
| [`data/raw/`](data/raw/) | Included original datasets |
| [`data/processed/`](data/processed/) | Reconstructed stock-date dataset and a basic data manifest |
| [`artifacts/models/`](artifacts/models/) | Four saved classifiers (two algorithms × two directions) |
| [`outputs/figures/`](outputs/figures/) | Six research figures in PNG and PDF (12 files) |
| [`outputs/tables/`](outputs/tables/) | Experiment metrics, held-out predictions, and figure manifest |
| [`outputs/reports/RESULTS_SUMMARY.md`](outputs/reports/RESULTS_SUMMARY.md) | Concise, automatically generated experimental results |
| `reversalwatch/` | Data preparation, model experiments (including PCA), plotting, and a results summary |
| `scripts/` | Unchanged environment setup and verification scripts |
| `tests/` | Ten simple automated tests |

### Key figures

| Subject | Figure |
|---|---|
| Model average precision, with event-rate baselines | [`exp1_model_comparison.png`](outputs/figures/exp1_model_comparison.png) |
| Precision-recall curves for upward and downward reversals | `exp1_precision_recall_up_30.png`, `exp1_precision_recall_down_30.png` |
| Confusion matrices for upward and downward reversals | `exp1_confusion_up_30.png`, `exp1_confusion_down_30.png` |
| Six original features versus three PCA components | [`exp2_pca_comparison.png`](outputs/figures/exp2_pca_comparison.png) |

All figures and captions appear in [`FIGURE_MANIFEST.csv`](outputs/tables/FIGURE_MANIFEST.csv).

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

Related research: Breiman, [*Random Forests*](https://doi.org/10.1023/A:1010933404324) (2001); Jolliffe, [*Principal Component Analysis*](https://doi.org/10.1007/b98835) (2002); Jegadeesh and Titman, [*Returns to Buying Winners and Selling Losers*](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x) (1993); Pedregosa et al., [*Scikit-learn: Machine Learning in Python*](https://jmlr.org/papers/v12/pedregosa11a.html) (2011). Formal BibTeX entries are included in [`docs/REFERENCES.bib`](docs/REFERENCES.bib).

**Programming documentation used:** pandas [`pct_change`](https://pandas.pydata.org/docs/reference/api/pandas.Series.pct_change.html), [`rolling`](https://pandas.pydata.org/docs/reference/api/pandas.Series.rolling.html), and [`reindex`](https://pandas.pydata.org/docs/reference/api/pandas.Series.reindex.html); scikit-learn [`LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [`RandomForestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html), [`PCA`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html), [`StandardScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html), [`SimpleImputer`](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html), and [`Pipeline`](https://scikit-learn.org/stable/modules/compose.html); classification [AP](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html), [precision and recall](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html), [F1](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html), [precision–recall curves](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html), and [confusion matrices](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html); Matplotlib [plotting](https://matplotlib.org/stable/tutorials/pyplot.html) and [`savefig`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.savefig.html); [joblib model persistence](https://joblib.readthedocs.io/en/stable/persistence.html); and [pytest](https://docs.pytest.org/en/stable/getting-started.html).

**Environment and data references:** [uv installation](https://docs.astral.sh/uv/getting-started/installation/), [Python downloads](https://www.python.org/downloads/), and [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS). Non-obvious operations also have links in the relevant code comments; ordinary Python syntax is not individually cited.

This is a historical research project, **not a trading system**. It does not reveal private institutional positions or guarantee future results. Source code is covered by [`LICENSE`](LICENSE); historical datasets remain subject to their original providers' terms.
