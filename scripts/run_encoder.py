"""Fine-tune ModernBERT on one (size, seed) config and write predictions.

Usage: python scripts/run_encoder.py --size 200 --seed 42
Writes results/encoder_ft{size}_seed{seed}.csv (calibration + eval rows).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from common import data as D
from common.encoder import predict_encoder, train_encoder
from common.io import save_predictions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True, choices=D.FT_SIZES)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ds = D.load_sst2()
    splits = D.make_splits(ds)
    _, tr_texts, tr_labels = D.get_examples(ds, f"ft:{args.size}_{args.seed}", splits)

    print(f"[encoder] training size={args.size} seed={args.seed} n={len(tr_texts)}", flush=True)
    model, tok = train_encoder(tr_texts, tr_labels, seed=args.seed)

    rows = []
    for split in ("calibration", "eval"):
        idx, texts, labels = D.get_examples(ds, split, splits)
        logits, lat = predict_encoder(model, tok, texts)
        p = np.exp(logits - logits.max(1, keepdims=True))
        p = p / p.sum(1, keepdims=True)
        for i in range(len(texts)):
            rows.append(dict(
                idx=idx[i], split=split, true_label=labels[i],
                p_positive=round(float(p[i, 1]), 6), p_negative=round(float(p[i, 0]), 6),
                logit_positive=round(float(logits[i, 1]), 6),
                logit_negative=round(float(logits[i, 0]), 6),
                coverage="", latency_ms=round(float(lat[i]), 3),
                model="modernbert-base", setting=f"ft{args.size}", seed=args.seed,
            ))
        acc = float(((p[:, 1] >= 0.5).astype(int) == np.array(labels)).mean())
        print(f"[encoder] {split}: n={len(texts)} acc={acc:.4f} "
              f"mean_lat={lat.mean():.1f}ms", flush=True)

    out = args.out or D.ROOT / "results" / f"encoder_ft{args.size}_seed{args.seed}.csv"
    print("[encoder] wrote", save_predictions(rows, out))


if __name__ == "__main__":
    main()
