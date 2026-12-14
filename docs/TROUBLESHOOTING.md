# Grader quick fixes — no frontend needed

### 1. `python` uses the wrong version / Python 3.15 crashes with compiled libraries
Install **64-bit Python 3.11, 3.12, or 3.13**. Run `bash scripts/setup.sh` (Linux/macOS) or `powershell -ExecutionPolicy Bypass -File scripts/setup.ps1` (Windows), which explicitly selects a supported interpreter and creates `.venv`. Do not use a previously created virtual environment from a different Python version. No SSH, localhost port, or web browser is needed.

### 2. `No module named numpy` / `No module named sklearn`
Use the virtual-env interpreter directly: `.venv/bin/python run.py verify --full` (Linux/macOS), or `.\.venv\Scripts\python.exe run.py verify --full` (PowerShell). If needed rerun the setup script. Merely running global `python` may select a different interpreter.

### 3. `pip install` fails or dependency wheels are incompatible
Check `python --version` is 3.11, 3.12, or 3.13 and `python -m pip --version` refers to `.venv`. If a previously created `.venv` is broken, **rename or remove that environment folder only** (never delete the `data/raw` or `.git` folders), then rerun setup. Installation requires internet once, but training and figures do not.

### 4. `FileNotFoundError: source data` / missing data hash
The repository must include `data/raw/stocks/*.csv`, `data/raw/benchmarks/{SPY,QQQ}.csv`, and `data/raw/market/VIXCLS.csv`. Re-extract the complete submission ZIP; do not rename or substitute a stock ticker's CSV. `data/processed/data_manifest.json` verifies checksums after rebuilding.

### 5. `exp3` says exp1 metrics are missing
The separate experiment commands are optional and have dependencies: run `python run.py exp1` before `python run.py exp3`. **Simplest fix: `python run.py all`**, which always uses the correct ordering.

### 6. Figures cannot be displayed over SSH or on a headless Linux machine
They are deliberately **not displayed interactively**. Matplotlib uses the `Agg` noninteractive backend and writes `.png` and `.pdf` files to `outputs/figures/`. Open the files on your local machine or transfer them later. There is no browser server to start and no port to forward.

### 7. `.joblib` file fails to load due to scikit-learn version mismatch
Serialized models can be version-dependent. Do not load the old project's saved artifacts. Use `.venv/bin/python run.py all` (or the Windows equivalent) to regenerate the models from the source snapshots using the pinned package versions. **Never load untrusted third-party joblib files.**

### 8. Results do not match your old presentation numbers
The replacement uses the newly provided corrected raw stock and market CSVs, **ten** features (rather than the previous 15), and retrained classifiers. Small or large differences from earlier presentations are expected and must not be hidden. Use `outputs/reports/RESULTS_SUMMARY.md` and regenerated tables as the source of truth. Run full verification to confirm.

### 9. I want to regenerate a specific graph
Run `python run.py figures` once; it renders the whole set automatically without retraining. Open the desired named PNG/PDF (README has a list). To regenerate everything, use `python run.py verify --full`.

### 10. Tests fail on a freshly extracted ZIP
From the repository root run `python run.py verify --full`. It regenerates all dependencies, runs the audit, then executes all test functions. If the first failing test mentions raw data, inspect the original CSV and its SHA-256 hash; if it mentions package imports, rerun setup. **Do not modify the reported scores by hand.**

### 11. `Permission denied` when running setup script
Use `bash scripts/setup.sh` rather than `./scripts/setup.sh`. Windows should use `powershell -ExecutionPolicy Bypass -File scripts/setup.ps1`.

### 12. Can I use more stocks or 13F filings?
Not in the reproducibility-focused core experiment. The original supplied SEC 13F archives exceed a gigabyte, have time lags, and are not direct observations of short exposures. See `docs/DATA_SOURCES.md`. Additional input sources would require rebuilding the point-in-time data design and repeating validation.
