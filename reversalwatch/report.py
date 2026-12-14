"""Create a concise results digest from the reproducible experiment CSVs."""

from pathlib import Path

import pandas as pd

from .data import FEATURES, ROOT, TICKERS


def render_report(root: Path = ROOT):
    tables = root / "outputs" / "tables"
    metrics = pd.read_csv(tables / "exp1_model_metrics.csv")
    ablation = pd.read_csv(tables / "exp2_ablation_pca.csv")
    generalization = pd.read_csv(tables / "exp3_generalization_gaps.csv")

    test30 = metrics.loc[(metrics["split"] == "test") & (metrics["horizon"] == 30)]
    lines = [
        "# ReversalWatch — Computed Results",
        "",
        "*Automatically generated from the project's experiment CSVs. Do not edit the figures manually.*",
        "",
        "## Study overview",
        "",
        f"- **Data:** {len(TICKERS)} technology stocks, {len(FEATURES)} market features.",
        "- **Reversal:** A stock moves at least 5% in the previous 20 trading days, then moves at least 8% in the opposite direction within the forecast window.",
        "- **Time split:** Training 2018–2022; validation 2023–2024; held-out testing 2025–2026. Forward-label windows crossing split boundaries are excluded.",
        "- **Results below:** 30-trading-day forecasts. Other horizons (10, 20, 60 days) are available in the CSV tables.",
        "",
        "## Experiment 1 — Predicting reversals",
        "",
        "| Direction | Model | Events / Test n | AP | Baseline | F1 | Precision | Recall | False positives |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in test30.iterrows():
        lines.append(
            f'| {r.direction.capitalize()} | {r.model.replace("_", " ").title()} | '
            f'{int(r.events)} / {int(r.n)} | {r.average_precision:.3f} | {r.event_rate:.3f} | '
            f'{r.f1:.3f} | {r.precision:.3f} | {r.recall:.3f} | {int(r.fp)} |'
        )

    lines += [
        "",
        "**Reading the table:** AP measures how well the model *ranks* reversal events; it is not the percentage of correct predictions. Baseline is the observed event rate. Precision describes how often a reversal warning was correct; recall describes how many actual reversals were detected. False positives are incorrect warnings.",
        "",
        "## Experiment 2 — Effect of input features",
        "",
        "| Direction | Model | Stock only AP | + SPY/QQQ AP | + VIX AP | PCA (5 components) AP |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for direction in ("up", "down"):
        for model in ("logistic_regression", "random_forest"):
            rows = ablation.loc[
                (ablation["split"] == "test")
                & (ablation["direction"] == direction)
                & (ablation["model"] == model)
            ].set_index("variant")
            vals = [
                rows.loc[variant, "average_precision"]
                for variant in (
                    "stock_only",
                    "stock_plus_spy_qqq",
                    "stock_plus_spy_qqq_vix",
                    "pca_5_components",
                )
            ]
            lines.append(
                f'| {direction.capitalize()} | {model.replace("_", " ").title()} | '
                + " | ".join(f"{val:.3f}" for val in vals) + " |"
            )

    lines += [
        "",
        "**Reading the table:** The first three columns add broader market data to stock-only features. PCA compresses ten features into five components. Higher AP is better, but adding features or applying PCA does not guarantee an improvement. K-Means results are descriptive, not supervised reversal predictions.",
        "",
        "## Experiment 3 — Generalization across time",
        "",
        "| Direction | Model | Train AP | Validation AP | Test AP | Train–validation gap |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, r in generalization.loc[generalization["horizon"] == 30].iterrows():
        lines.append(
            f'| {r.direction.capitalize()} | {r.model.replace("_", " ").title()} | '
            f'{r.train:.3f} | {r.validation:.3f} | {r.test:.3f} | {r.train_val_ap_gap:.3f} |'
        )
    lines += [
        "",
        "**Reading the table:** A large positive train–validation gap may indicate overfitting, although changes in market conditions and event rates also affect AP. The test period was not used to select models or thresholds.",
        "",
        "## Reproduce and inspect",
        "",
        "From the project directory, after completing setup:",
        "",
        "```bash",
        ".venv/bin/python run.py verify --full",
        "```",
        "",
        "On Windows PowerShell, run `& .\\.venv\\Scripts\\python.exe run.py verify --full` instead.",
        "",
        "Full metrics: `outputs/tables/`. Charts: `outputs/figures/`. This file summarizes historical, overlapping stock-date observations—not independent trades or evidence of profitable trading.",
        "",
    ]
    out = root / "outputs" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "RESULTS_SUMMARY.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Wrote {path.relative_to(root)}", flush=True)
    return path
