"""Qwen3-0.6B label-probability runs.

Usage: python scripts/run_llm.py --shots 0            (deterministic, seed=na)
       python scripts/run_llm.py --shots 4 --seed 42  (shot-order seed)
Writes results/llm_{shots}shot[_seed{seed}].csv (calibration + eval rows).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from huggingface_hub import HfApi

from common import data as D
from common.io import save_predictions
from common.llm import BASE_MODEL_NAME, MODEL_NAME, build_prompt, load_llm, predict_llm, verbalizer_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, required=True, choices=[0, 4])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--template", default="A", choices=["A", "B"])
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--prompt-format", choices=["chat", "plain"], default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.shots > 0 and args.seed is None:
        ap.error("--seed required for few-shot runs")
    prompt_format = args.prompt_format or ("plain" if args.model == BASE_MODEL_NAME else "chat")
    if args.model == BASE_MODEL_NAME and prompt_format != "plain":
        ap.error("Base must use plain completion prompts, not the instruction chat template")

    ds = D.load_sst2()
    splits = D.make_splits(ds)
    shot_texts, shot_labels = (), ()
    if args.shots > 0:
        _, shot_texts, shot_labels = D.get_examples(ds, f"shots:{args.seed}", splits)

    revision = HfApi().model_info(args.model).sha
    model, tok = load_llm(args.model, revision=revision)
    pos_ids, neg_ids = verbalizer_ids(tok)
    print(f"[llm] {args.model} shots={args.shots} seed={args.seed} "
          f"verbalizers pos={pos_ids} neg={neg_ids}", flush=True)

    seed_str = "na" if args.shots == 0 else args.seed
    setting = f"{args.shots}shot" + ("" if args.template == "A" else "B")
    if prompt_format == "plain":
        setting += "-plain"
    model_tag = args.model.split("/")[-1].lower()
    label_ids = set(pos_ids + neg_ids)
    rows = []
    diagnostics = {}
    for split in ("calibration", "eval"):
        idx, texts, labels = D.get_examples(ds, split, splits)
        logits, cov, lat, top1 = predict_llm(
            model, tok, texts, shot_texts, shot_labels, template=args.template,
            prompt_format=prompt_format)
        p = np.exp(logits - logits.max(1, keepdims=True))
        p = p / p.sum(1, keepdims=True)
        for i in range(len(texts)):
            rows.append(dict(
                idx=idx[i], split=split, true_label=labels[i],
                p_positive=round(float(p[i, 1]), 6), p_negative=round(float(p[i, 0]), 6),
                logit_positive=round(float(logits[i, 1]), 6),
                logit_negative=round(float(logits[i, 0]), 6),
                coverage=round(float(cov[i]), 6), latency_ms=round(float(lat[i]), 3),
                model=model_tag, setting=setting, seed=seed_str,
            ))
        acc = float(((p[:, 1] >= 0.5).astype(int) == np.array(labels)).mean())
        in_vocab = float(np.mean([t in label_ids for t in top1]))
        diagnostics[split] = {
            "n": len(texts), "top1_is_label": in_vocab,
            "coverage_mean": float(cov.mean()), "coverage_min": float(cov.min()),
            "coverage_below_0.9": int((cov < 0.9).sum()),
            "top1_token_ids": top1,
        }
        print(f"[llm] {split}: n={len(texts)} acc={acc:.4f} cov_mean={cov.mean():.4f} "
              f"cov_min={cov.min():.4f} top1_is_label={in_vocab:.3f} "
              f"mean_lat={lat.mean():.1f}ms", flush=True)

    name = f"llm_{setting}" + ("" if seed_str == "na" else f"_seed{seed_str}")
    if args.model != MODEL_NAME:
        name += f"_{model_tag}"
    out = args.out or D.ROOT / "results" / f"{name}.csv"
    print("[llm] wrote", save_predictions(rows, out))
    Path(out).with_suffix(".json").write_text(json.dumps({
        "model": args.model, "revision": revision,
        "prompt_format": prompt_format, "template": args.template,
        "shots": args.shots, "seed": seed_str,
        "shot_indices": splits["shots"][str(args.seed)] if args.shots else [],
        "rendered_prompt": tok.decode(build_prompt(
            tok, "a fine film .", shot_texts, shot_labels, args.template, prompt_format)[0]),
        "positive_token_ids": pos_ids, "negative_token_ids": neg_ids,
        "diagnostics": diagnostics,
    }, indent=2))


if __name__ == "__main__":
    main()
