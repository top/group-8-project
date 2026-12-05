"""Unified prediction-file IO. One CSV per run, one row per example."""

import csv
from pathlib import Path

COLUMNS = [
    "idx",            # example index within its official split
    "split",          # "eval" or "calibration"
    "true_label",     # 0/1
    "p_positive",     # normalized over the two labels
    "p_negative",
    "logit_positive", # raw 2-class scores (for temperature scaling)
    "logit_negative",
    "coverage",       # LLM only: P(pos)+P(neg) over full vocab, pre-normalization
    "latency_ms",     # per-example forward time, batch size 1
    "model",          # e.g. "modernbert-base", "qwen3-0.6b"
    "setting",        # e.g. "ft200", "0shot", "4shot"
    "seed",           # training/shot-order seed; "na" for deterministic runs
]


def save_predictions(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    return path


def load_predictions(paths):
    """Load one or many prediction CSVs into a pandas DataFrame."""
    import pandas as pd

    if isinstance(paths, (str, Path)):
        paths = [paths]
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df["seed"] = df["seed"].astype(str)
    return df
