"""SST-2 data and fixed calibration, fine-tuning, and few-shot splits."""

import json
import random
from pathlib import Path

DATASET = "stanfordnlp/sst2"
SEEDS = [13, 42, 2026]
FT_SIZES = [50, 200, 1000]
N_SHOTS = 4
CAL_SIZE = 1000
_SHOT_OFFSET = 5000  # Keeps shots outside the fine-tuning samples for the same seed.

ROOT = Path(__file__).resolve().parent.parent
SPLITS_FILE = ROOT / "results" / "splits.json"
LABEL_WORDS = {0: "negative", 1: "positive"}


def load_sst2():
    from datasets import load_dataset

    return load_dataset(DATASET)


def make_splits(ds=None, out_file: Path = SPLITS_FILE) -> dict:
    if out_file.exists():
        return json.loads(out_file.read_text())
    if ds is None:
        ds = load_sst2()
    labels = ds["train"]["label"]
    pos = [i for i, l in enumerate(labels) if l == 1]
    neg = [i for i, l in enumerate(labels) if l == 0]
    master = random.Random(0)
    master.shuffle(pos)
    master.shuffle(neg)

    cal = sorted(pos[: CAL_SIZE // 2] + neg[: CAL_SIZE // 2])
    pool_pos, pool_neg = pos[CAL_SIZE // 2 :], neg[CAL_SIZE // 2 :]

    splits = {"eval": "validation:all", "calibration": cal, "ft": {}, "shots": {}}
    for seed in SEEDS:
        r = random.Random(seed)
        pp, nn = pool_pos[:], pool_neg[:]
        r.shuffle(pp)
        r.shuffle(nn)
        for size in FT_SIZES:
            splits["ft"][f"{size}_{seed}"] = sorted(pp[: size // 2] + nn[: size // 2])
        shots = (
            pp[_SHOT_OFFSET : _SHOT_OFFSET + N_SHOTS // 2]
            + nn[_SHOT_OFFSET : _SHOT_OFFSET + N_SHOTS // 2]
        )
        r.shuffle(shots)
        splits["shots"][str(seed)] = shots

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(splits))
    return splits


def get_examples(ds, split_name: str, splits: dict):
    """Return (indices, texts, labels) for 'eval', 'calibration', 'ft:SIZE_SEED' or 'shots:SEED'."""
    if split_name == "eval":
        d = ds["validation"]
        idx = list(range(len(d)))
        return idx, d["sentence"], d["label"]
    if split_name == "calibration":
        idx = splits["calibration"]
    elif split_name.startswith("ft:"):
        idx = splits["ft"][split_name.split(":", 1)[1]]
    elif split_name.startswith("shots:"):
        idx = splits["shots"][split_name.split(":", 1)[1]]
    else:
        raise ValueError(split_name)
    d = ds["train"].select(idx)
    return idx, d["sentence"], d["label"]
