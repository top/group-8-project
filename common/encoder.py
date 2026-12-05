"""ModernBERT fine-tuning and prediction (manual loop; no Trainer/accelerate dep)."""

import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "answerdotai/ModernBERT-base"
MAX_LEN = 128
LR = 2e-5
BATCH_SIZE = 16
EPOCHS = 10  # fixed across supervision sizes; stated in the protocol


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _encode(tok, texts):
    return tok(list(texts), truncation=True, max_length=MAX_LEN, padding="max_length",
               return_tensors="pt")


def train_encoder(texts, labels, seed, model_name=MODEL_NAME, epochs=EPOCHS,
                  lr=LR, batch_size=BATCH_SIZE):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = _device()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(dev).train()

    enc = _encode(tok, texts)
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels))
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    for _ in range(epochs):
        for ids, mask, y in dl:
            ids, mask, y = ids.to(dev), mask.to(dev), y.to(dev)
            out = model(input_ids=ids, attention_mask=mask, labels=y)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
    model.eval()
    return model, tok


@torch.no_grad()
def predict_encoder(model, tok, texts, warmup=3):
    """Batch-size-1 forward passes with per-example latency. Returns (logits Nx2, latency_ms)."""
    dev = _device()
    model.eval()
    # warmup (not recorded)
    for t in texts[:warmup]:
        e = tok(t, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(dev)
        model(**e)
    logits, lat = [], []
    for t in texts:
        e = tok(t, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(**e)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) * 1000)
        logits.append(out.logits[0].float().cpu().numpy())
    return np.stack(logits), np.array(lat)
