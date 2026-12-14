# Automated verification

After completing the environment setup in `README.md`, run the full verification command from the project folder:

```bash
.venv/bin/python run.py verify --full
```

In Windows PowerShell:

```powershell
& .\.venv\Scripts\python.exe run.py verify --full
```

This rebuilds the stock-date dataset from original CSVs, trains Logistic Regression and Random Forest for upward and downward 30-day reversals, compares stock-only and stock-plus-market input features, creates six figures (PNG/PDF), checks saved outputs, and runs the automated tests.

Successful completion prints `FULL VERIFICATION PASSED.`. All input datasets are under `data/raw/`, and all generated results are under `outputs/` and `artifacts/`.
