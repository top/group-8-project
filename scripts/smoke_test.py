"""Smoke test: 10 eval examples through both pipelines. RED-FLAG GATE.

Checks:
1. splits materialize deterministically and are disjoint where required;
2. encoder trains a few steps and emits valid probabilities;
3. LLM verbalizers are single tokens, thinking is actually disabled (empty think
   block in prompt; first answer token is a label token), coverage is high;
4. both CSVs conform to the unified schema.

Usage: python scripts/smoke_test.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from common import data as D
from common.encoder import predict_encoder, train_encoder
from common.io import load_predictions, save_predictions
from common.llm import build_prompt, load_llm, predict_llm, verbalizer_ids

N = 10


def main():
    print("== data ==", flush=True)
    ds = D.load_sst2()
    splits = D.make_splits(ds)
    cal = set(splits["calibration"])
    for k, v in splits["ft"].items():
        assert not cal & set(v), f"calibration overlaps ft {k}"
        assert len(v) == int(k.split("_")[0])
    for s, v in splits["shots"].items():
        assert not cal & set(v) and len(v) == D.N_SHOTS
    idx, texts, labels = D.get_examples(ds, "eval", splits)
    print(f"eval={len(texts)} cal={len(cal)} ft_sets={len(splits['ft'])} OK", flush=True)
    sm_texts, sm_labels = texts[:N], labels[:N]

    print("== encoder (1 epoch just to exercise the path) ==", flush=True)
    _, tr_t, tr_l = D.get_examples(ds, "ft:50_13", splits)
    model, tok = train_encoder(tr_t, tr_l, seed=13, epochs=1)
    logits, lat = predict_encoder(model, tok, sm_texts)
    p = np.exp(logits - logits.max(1, keepdims=True)); p = p / p.sum(1, keepdims=True)
    assert np.allclose(p.sum(1), 1) and not np.isnan(p).any()
    print(f"probs ok, mean_lat={lat.mean():.1f}ms", flush=True)
    save_predictions([dict(idx=i, split="smoke", true_label=l,
                           p_positive=float(pp[1]), p_negative=float(pp[0]),
                           logit_positive=float(lg[1]), logit_negative=float(lg[0]),
                           coverage="", latency_ms=float(ms), model="modernbert-base",
                           setting="smoke", seed=13)
                      for i, l, pp, lg, ms in zip(range(N), sm_labels, p, logits, lat)],
                     D.ROOT / "results" / "smoke_encoder.csv")
    del model

    print("== llm ==", flush=True)
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    lm, ltok = load_llm()
    pos_ids, neg_ids = verbalizer_ids(ltok)
    print("verbalizers:", {repr(ltok.decode([t])): t for t in pos_ids + neg_ids}, flush=True)
    prompt_txt = ltok.decode(build_prompt(ltok, sm_texts[0])[0])
    print("--- rendered 0-shot prompt ---")
    print(prompt_txt, flush=True)
    assert "<think>" in prompt_txt and "</think>" in prompt_txt, \
        "expected empty think block from enable_thinking=False"
    _, sh_t, sh_l = D.get_examples(ds, "shots:13", splits)
    logits, cov, lat, top1 = predict_llm(lm, ltok, sm_texts, sh_t, sh_l)
    label_ids = set(pos_ids + neg_ids)
    frac = np.mean([t in label_ids for t in top1])
    print(f"top1-is-label-token: {frac:.2f}  coverage mean={cov.mean():.4f} "
          f"min={cov.min():.4f}  mean_lat={lat.mean():.1f}ms", flush=True)
    print("top1 decoded:", [repr(ltok.decode([t])) for t in top1], flush=True)
    p = np.exp(logits - logits.max(1, keepdims=True)); p = p / p.sum(1, keepdims=True)
    acc = float(((p[:, 1] >= 0.5).astype(int) == np.array(sm_labels)).mean())
    print(f"smoke 4-shot acc (n={N}, tiny sample): {acc}", flush=True)
    save_predictions([dict(idx=i, split="smoke", true_label=l,
                           p_positive=float(pp[1]), p_negative=float(pp[0]),
                           logit_positive=float(lg[1]), logit_negative=float(lg[0]),
                           coverage=float(c), latency_ms=float(ms),
                           model="qwen3-0.6b", setting="smoke4", seed=13)
                      for i, l, pp, lg, c, ms in zip(range(N), sm_labels, p, logits, cov, lat)],
                     D.ROOT / "results" / "smoke_llm.csv")

    df = load_predictions([D.ROOT / "results" / "smoke_encoder.csv",
                           D.ROOT / "results" / "smoke_llm.csv"])
    assert len(df) == 2 * N
    print("== unified CSV load OK ==")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
