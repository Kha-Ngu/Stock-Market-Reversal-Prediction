# Testing and reproduction

The project intentionally uses **ten simple pytest tests** for an undergraduate-level implementation. The tests check that the source files exist, the dataset has the expected shape, a return feature is calculated correctly, upward/downward labels work on tiny synthetic examples, the last 30 days remain unlabeled, train/test periods do not overlap, both model types can fit and predict, and the expected saved artifacts are produced.

The complete verification runs the entire project before the tests:

**Linux/macOS:**

```bash
.venv/bin/python run.py verify --full
```

**Windows PowerShell:**

```powershell
& .\.venv\Scripts\python.exe run.py verify --full
```

Expected final lines: `10 passed` and `FULL VERIFICATION PASSED.`

All raw CSVs are included for offline reproduction. Package setup remains unchanged from the prior version. For technical examples of pytest assertions and fixtures, see the official [pytest documentation](https://docs.pytest.org/en/stable/getting-started.html).
