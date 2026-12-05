"""Calibration metrics and temperature scaling for binary predictions."""

import numpy as np

N_BINS = 15


def _softmax2(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def accuracy(p_positive, labels):
    pred = (np.asarray(p_positive) >= 0.5).astype(int)
    return float((pred == np.asarray(labels)).mean())


def confidence(p_positive):
    p = np.asarray(p_positive, dtype=float)
    return np.maximum(p, 1.0 - p)


def _bin_stats(p_positive, labels, n_bins=N_BINS):
    p = np.asarray(p_positive, dtype=float)
    y = np.asarray(labels)
    conf = confidence(p)
    correct = ((p >= 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # right-inclusive last bin so conf == 1.0 lands in bin n_bins-1
    which = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, n_bins - 1)
    counts = np.bincount(which, minlength=n_bins)
    sum_conf = np.bincount(which, weights=conf, minlength=n_bins)
    sum_corr = np.bincount(which, weights=correct, minlength=n_bins)
    with np.errstate(invalid="ignore"):
        avg_conf = np.where(counts > 0, sum_conf / np.maximum(counts, 1), np.nan)
        avg_acc = np.where(counts > 0, sum_corr / np.maximum(counts, 1), np.nan)
    return counts, avg_conf, avg_acc


def ece(p_positive, labels, n_bins=N_BINS):
    counts, avg_conf, avg_acc = _bin_stats(p_positive, labels, n_bins)
    mask = counts > 0
    gaps = np.abs(avg_conf[mask] - avg_acc[mask])
    return float((counts[mask] / counts.sum() * gaps).sum())


def mce(p_positive, labels, n_bins=N_BINS):
    counts, avg_conf, avg_acc = _bin_stats(p_positive, labels, n_bins)
    mask = counts > 0
    return float(np.abs(avg_conf[mask] - avg_acc[mask]).max())


def brier(p_positive, labels):
    """Binary convention: squared error on P(positive)."""
    p = np.asarray(p_positive, dtype=float)
    y = np.asarray(labels, dtype=float)
    return float(((p - y) ** 2).mean())


def nll(p_positive, labels, eps=1e-12):
    p = np.asarray(p_positive, dtype=float)
    y = np.asarray(labels)
    p_true = np.where(y == 1, p, 1.0 - p)
    return float(-np.log(np.clip(p_true, eps, 1.0)).mean())


def mean_conf_minus_acc(p_positive, labels):
    """Positive value = overconfident on average."""
    return float(confidence(p_positive).mean() - accuracy(p_positive, labels))


def summarize(p_positive, labels, n_bins=N_BINS):
    return {
        "accuracy": accuracy(p_positive, labels),
        "mean_confidence": float(confidence(p_positive).mean()),
        "conf_minus_acc": mean_conf_minus_acc(p_positive, labels),
        "ece": ece(p_positive, labels, n_bins),
        "mce": mce(p_positive, labels, n_bins),
        "brier": brier(p_positive, labels),
        "nll": nll(p_positive, labels),
        "n": int(len(np.asarray(labels))),
    }


def apply_temperature(logits, T):
    return _softmax2(np.asarray(logits, dtype=float) / T)[:, 1]  # p_positive


def _nll_at(logits, labels, T):
    return nll(apply_temperature(logits, T), labels)


def fit_temperature(logits, labels, lo=0.05, hi=20.0, iters=80):
    """Scalar T minimizing NLL on the calibration set, golden-section in log-space.

    Dependency-free (no scipy); NLL in T is well-behaved for this use."""
    import math

    a, b = math.log(lo), math.log(hi)
    phi = (math.sqrt(5.0) - 1) / 2
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc = _nll_at(logits, labels, math.exp(c))
    fd = _nll_at(logits, labels, math.exp(d))
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _nll_at(logits, labels, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _nll_at(logits, labels, math.exp(d))
    return float(math.exp((a + b) / 2))


def reliability_curve(p_positive, labels, n_bins=N_BINS):
    """Returns (bin_counts, bin_avg_confidence, bin_avg_accuracy) for diagrams."""
    return _bin_stats(p_positive, labels, n_bins)
