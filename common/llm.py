"""Qwen3 next-token label scores and full-vocabulary coverage."""

import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-0.6B"
BASE_MODEL_NAME = "Qwen/Qwen3-0.6B-Base"
POS_WORDS = ["positive", " positive", "Positive", " Positive"]
NEG_WORDS = ["negative", " negative", "Negative", " Negative"]

INSTRUCTION = (
    "Classify the sentiment of the movie review as positive or negative. "
    "Answer with exactly one word: positive or negative."
)
INSTRUCTION_B = (
    "Is the sentiment of the following movie review positive or negative? "
    "Respond with only the single word 'positive' or 'negative'."
)


def load_llm(model_name=MODEL_NAME, revision=None):
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, revision=revision)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    return model, tok


def verbalizer_ids(tok):
    """Single-token ids for each label word variant. Returns (pos_ids, neg_ids)."""
    def ids(words):
        out = []
        for w in words:
            t = tok.encode(w, add_special_tokens=False)
            if len(t) == 1:
                out.append(t[0])
        return sorted(set(out))

    pos, neg = ids(POS_WORDS), ids(NEG_WORDS)
    assert pos and neg, "no single-token verbalizers found - check tokenizer"
    return pos, neg


def build_prompt(tok, text, shot_texts=(), shot_labels=(), template="A", prompt_format="chat"):
    if template not in ("A", "B") or prompt_format not in ("chat", "plain"):
        raise ValueError("Expected template A/B and prompt format chat/plain")
    if len(shot_texts) != len(shot_labels) or any(l not in (0, 1) for l in shot_labels):
        raise ValueError("Each shot needs a binary label")
    instruction = INSTRUCTION if template == "A" else INSTRUCTION_B
    parts = [instruction, ""]
    for s, l in zip(shot_texts, shot_labels):
        parts += [f"Review: {s.strip()}", f"Sentiment: {'positive' if l == 1 else 'negative'}", ""]
    parts += [f"Review: {text.strip()}", "Sentiment:"]
    text = "\n".join(parts)
    if prompt_format == "chat":
        messages = [{"role": "user", "content": text}]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids


@torch.no_grad()
def predict_llm(model, tok, texts, shot_texts=(), shot_labels=(), template="A", warmup=3,
                prompt_format="chat"):
    """Returns (logits Nx2 [neg,pos], coverage N, latency_ms N, top1_token_ids N)."""
    dev = next(model.parameters()).device
    pos_ids, neg_ids = verbalizer_ids(tok)
    for t in texts[:warmup]:
        model(build_prompt(tok, t, shot_texts, shot_labels, template, prompt_format).to(dev))
    logits2, cov, lat, top1 = [], [], [], []
    for t in texts:
        ids = build_prompt(tok, t, shot_texts, shot_labels, template, prompt_format).to(dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(ids)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) * 1000)
        v = out.logits[0, -1].float().cpu()
        logp = torch.log_softmax(v, dim=-1)
        z_pos = torch.logsumexp(v[pos_ids], 0).item()
        z_neg = torch.logsumexp(v[neg_ids], 0).item()
        logits2.append([z_neg, z_pos])
        cov.append(float(logp[pos_ids + neg_ids].exp().sum()))
        top1.append(int(v.argmax()))
    return np.array(logits2), np.array(cov), np.array(lat), top1
