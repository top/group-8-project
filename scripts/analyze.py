"""Reproduce the main table and figures from the prediction CSVs in results/.

Usage: python scripts/analyze.py
Writes results/main_table.csv, results/per_run.csv, results/figures/*.png
and prints the aggregated table.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from common import analysis as A
from common import data as D
from common.io import load_predictions


def main():
    results = D.ROOT / "results"
    files = (sorted(results.glob("encoder_ft*_seed*.csv"))
             + sorted(results.glob("llm_0shot.csv"))
             + sorted(results.glob("llm_4shot_seed*.csv")))
    df = load_predictions(files)
    print(f"{len(df)} rows from {len(files)} runs")

    per_run = A.per_run_metrics(df)
    table = A.main_table(per_run)
    per_run.to_csv(D.ROOT / "results" / "per_run.csv", index=False)
    table.to_csv(D.ROOT / "results" / "main_table.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["model", "setting", "scaled", "acc", "acc_sd", "conf", "gap",
            "ece", "ece_sd", "brier", "T", "lat_ms", "cov", "seeds"]
    print(table[cols].sort_values(["model", "setting", "scaled"]).to_string(index=False))

    fig_dir = D.ROOT / "results" / "figures"
    fig_dir.mkdir(exist_ok=True)
    A.plot_reliability(df, [
        ("modernbert-base", "ft200", "ModernBERT ft200"),
        ("modernbert-base", "ft1000", "ModernBERT ft1000"),
        ("qwen3-0.6b", "0shot", "Qwen3-0.6B 0-shot"),
        ("qwen3-0.6b", "4shot", "Qwen3-0.6B 4-shot"),
    ], path=fig_dir / "reliability.png")
    A.plot_supervision_curves(per_run, path=fig_dir / "supervision.png")
    print("figures ->", fig_dir)


if __name__ == "__main__":
    main()
