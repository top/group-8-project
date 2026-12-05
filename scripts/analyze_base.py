"""Summarize paired plain-prompt control runs without changing the main results."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from common import analysis as A
from common import data as D
from common.io import load_predictions


def main():
    files = sorted((D.ROOT / "results").glob("llm_*-plain*.csv"))
    if len(files) != 8:
        raise ValueError(f"Expected eight complete paired control runs, found {len(files)}")
    diagnostic_rows = []
    manifests = {}
    for path in files:
        metadata = json.loads(path.with_suffix(".json").read_text())
        frame = pd.read_csv(path)
        key = (metadata["model"].split("/")[-1].lower(), frame["setting"].iloc[0],
               str(metadata["seed"]))
        if key in manifests:
            raise ValueError(f"Duplicate control run: {key}")
        manifests[key] = metadata
        for split in ("calibration", "eval"):
            sub = frame[frame["split"] == split]
            expected = 1000 if split == "calibration" else 872
            if len(sub) != expected or sub["idx"].duplicated().any():
                raise ValueError(f"Incomplete or duplicate examples in {path.name}: {split}")
        ev = frame[frame["split"] == "eval"]
        pred = (ev["p_positive"].to_numpy() >= 0.5).astype(int)
        y = ev["true_label"].to_numpy()
        diagnostic_rows.append({
            "model": ev["model"].iloc[0], "setting": ev["setting"].iloc[0],
            "seed": str(metadata["seed"]), "revision": metadata["revision"],
            "coverage_mean": ev["coverage"].mean(), "coverage_min": ev["coverage"].min(),
            "coverage_below_0.9": int((ev["coverage"] < 0.9).sum()),
            "top1_is_label": metadata["diagnostics"]["eval"]["top1_is_label"],
            "predicted_positive_rate": float(pred.mean()),
            "negative_accuracy": float((pred[y == 0] == 0).mean()),
            "positive_accuracy": float((pred[y == 1] == 1).mean()),
        })

    df = load_predictions(files)
    for (setting, seed), group in df.groupby(["setting", "seed"]):
        base = group[group["model"] == "qwen3-0.6b-base"].sort_values(["split", "idx"])
        instruct = group[group["model"] == "qwen3-0.6b"].sort_values(["split", "idx"])
        if not np.array_equal(base[["idx", "true_label", "split"]].values,
                              instruct[["idx", "true_label", "split"]].values):
            raise ValueError(f"Unpaired samples in {setting}/{seed}")
        manifest_seed = "na" if setting == "0shot-plain" else seed
        base_meta = manifests[("qwen3-0.6b-base", setting, manifest_seed)]
        instruct_meta = manifests[("qwen3-0.6b", setting, manifest_seed)]
        for field in ("rendered_prompt", "shot_indices", "positive_token_ids", "negative_token_ids"):
            if base_meta[field] != instruct_meta[field]:
                raise ValueError(f"Mismatched {field} in {setting}/{seed}")

    per_run = A.per_run_metrics(df)
    table = A.main_table(per_run)
    base = per_run[per_run["model"] == "qwen3-0.6b-base"]
    instruct = per_run[per_run["model"] == "qwen3-0.6b"]
    paired = base.merge(instruct, on=["setting", "seed", "scaled"], suffixes=("_base", "_instruct"),
                        validate="one_to_one")
    differences = paired[["setting", "seed", "scaled"]].copy()
    for metric in ("accuracy", "mean_confidence", "conf_minus_acc", "ece", "brier", "nll"):
        differences[metric + "_instruct_minus_base"] = (
            paired[metric + "_instruct"] - paired[metric + "_base"])

    out = D.ROOT / "results" / "base_control"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "main_table.csv", index=False)
    per_run.to_csv(out / "per_run.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(out / "diagnostics.csv", index=False)
    differences.to_csv(out / "paired_differences.csv", index=False)
    A.plot_reliability(df, [
        ("qwen3-0.6b-base", "0shot-plain", "Base / 0-shot / plain"),
        ("qwen3-0.6b", "0shot-plain", "Instruction / 0-shot / plain"),
        ("qwen3-0.6b-base", "4shot-plain", "Base / 4-shot / plain"),
        ("qwen3-0.6b", "4shot-plain", "Instruction / 4-shot / plain"),
    ], path=out / "reliability.png")
    print(table.to_string(index=False))
    print("\nCoverage / label diagnostics:\n", pd.DataFrame(diagnostic_rows).to_string(index=False))
    print("\nPaired differences (instruction minus Base):\n", differences.round(4).to_string(index=False))
    print("\nDifferences are checkpoint associations under fixed prompts, not isolated SFT/RL effects.")


if __name__ == "__main__":
    main()
