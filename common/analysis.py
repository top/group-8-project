"""Per-run metrics, aggregation, and plots from prediction CSVs."""

import numpy as np
import pandas as pd

from . import metrics as M


def _logits(sub):
    return np.stack([sub["logit_negative"].values, sub["logit_positive"].values], axis=1)


def per_run_metrics(df):
    """One row per (model, setting, seed, scaled in {False, True}), computed on eval rows."""
    rows = []
    for (model, setting, seed), g in df.groupby(["model", "setting", "seed"]):
        cal = g[g["split"] == "calibration"]
        ev = g[g["split"] == "eval"]
        T = M.fit_temperature(_logits(cal), cal["true_label"].values)
        for scaled in (False, True):
            p = M.apply_temperature(_logits(ev), T) if scaled else ev["p_positive"].values
            s = M.summarize(p, ev["true_label"].values)
            cov = ev["coverage"].astype(float)
            s.update(
                model=model, setting=setting, seed=seed, scaled=scaled,
                T=round(T, 4), latency_ms=float(ev["latency_ms"].mean()),
                coverage_mean=float(cov.mean()) if cov.notna().any() else np.nan,
                coverage_min=float(cov.min()) if cov.notna().any() else np.nan,
            )
            rows.append(s)
    return pd.DataFrame(rows)


def main_table(per_run):
    """Mean +/- std over seeds for each (model, setting, scaled)."""
    agg = (
        per_run.groupby(["model", "setting", "scaled"])
        .agg(
            acc=("accuracy", "mean"), acc_sd=("accuracy", "std"),
            conf=("mean_confidence", "mean"),
            gap=("conf_minus_acc", "mean"), gap_sd=("conf_minus_acc", "std"),
            ece=("ece", "mean"), ece_sd=("ece", "std"),
            brier=("brier", "mean"), brier_sd=("brier", "std"),
            nll=("nll", "mean"), T=("T", "mean"),
            lat_ms=("latency_ms", "mean"),
            cov=("coverage_mean", "mean"),
            seeds=("seed", "nunique"),
        )
        .reset_index()
    )
    return agg.round(4)


def pooled_eval(df, model, setting):
    """Eval rows pooled across seeds for one (model, setting) - for diagrams."""
    g = df[(df["model"] == model) & (df["setting"] == setting) & (df["split"] == "eval")]
    return g["p_positive"].values, g["true_label"].values


def plot_reliability(df, runs, path=None, n_bins=M.N_BINS):
    """runs: list of (model, setting, label). One reliability diagram, shared axes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0.5, 1], [0.5, 1], "k--", lw=1, label="perfect calibration")
    for model, setting, label in runs:
        p, y = pooled_eval(df, model, setting)
        counts, conf, acc = M.reliability_curve(p, y, n_bins)
        mask = counts > 0
        ax.plot(conf[mask], acc[mask], "o-", ms=4, label=label)
    ax.set_xlabel("mean confidence (bin)")
    ax.set_ylabel("accuracy (bin)")
    ax.set_xlim(0.45, 1.01)
    ax.set_ylim(0.0, 1.01)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


def plot_supervision_curves(per_run, path=None):
    """ECE and accuracy vs supervision, encoders (ft sizes) and LLM (shots) side by side."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pr = per_run[~per_run["scaled"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=False)
    for metric, ax in zip(["ece", "accuracy"], axes):
        col = "ece" if metric == "ece" else "accuracy"
        enc = pr[pr["setting"].str.startswith("ft")].copy()
        enc["x"] = enc["setting"].str.replace("ft", "").astype(int)
        e = enc.groupby("x")[col].agg(["mean", "std"]).reset_index()
        ax.errorbar(e["x"], e["mean"], yerr=e["std"], fmt="o-", label="ModernBERT (train size)")
        llm = pr[(pr["model"] == "qwen3-0.6b") & pr["setting"].isin(["0shot", "4shot"])].copy()
        llm["x"] = llm["setting"].str.replace("shot", "").astype(int)
        l = llm.groupby("x")[col].agg(["mean", "std"]).reset_index()
        ax2 = ax.twiny()
        ax2.errorbar(l["x"], l["mean"], yerr=l["std"], fmt="s--", color="C3",
                     label="Qwen3-0.6B (shots)")
        ax2.set_xticks(l["x"])
        ax.set_xscale("log")
        ax.set_xlabel("encoder training examples (log)")
        ax2.set_xlabel("LLM shots")
        ax.set_ylabel(metric.upper() if metric == "ece" else "accuracy")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig
