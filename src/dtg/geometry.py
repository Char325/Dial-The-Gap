"""Gap / residual decomposition, the lambda shift, and C3-style centering.

For projected modality vectors x and their captions' anchor vectors z (all unit length),
the alignment error splits into two parts:

    E||x - z||^2  =  ||Delta||^2  +  tr Cov(x - z),        Delta = E[x - z]
                     (the gap:       (the residual:
                      one constant    what varies from
                      offset)         example to example)

A single shift by Delta removes the first part; nothing simple removes the second.
"""
import numpy as np

from .heads import l2n


def gap_stats(x_items, z_texts, text_item, chunk=65536):
    """Gap and residual of one modality against the anchor, over every (item, caption) pair.

    x_items   (n_items, d)  projected unit vectors of images / clips
    z_texts   (n_caps, d)   unit anchor vectors of their captions
    text_item (n_caps,)     which item each caption describes
    Works in chunks, so 591k COCO captions never sit in memory as differences at once.
    """
    d = x_items.shape[1]
    total, sq, n = np.zeros(d, np.float64), 0.0, 0
    for s in range(0, len(z_texts), chunk):
        diff = x_items[text_item[s:s + chunk]] - z_texts[s:s + chunk]
        total += diff.sum(0, dtype=np.float64)
        sq += float((diff.astype(np.float64) ** 2).sum())
        n += len(diff)
    delta = total / n
    gap_sq = float(delta @ delta)
    mean_sq = sq / n                               # E||x - z||^2
    resid = mean_sq - gap_sq                       # tr Cov(x - z) = E||x - z||^2 - ||Delta||^2
    return {
        "delta": delta.astype(np.float32),
        "gap": float(np.sqrt(gap_sq)),             # ||Delta||
        "resid": resid,                            # tr Cov(x - z)
        "ratio": gap_sq / max(resid, 1e-12),       # ||Delta||^2 / tr Cov: how much of the error a shift can remove
        "mean_sq_err": mean_sq,
    }


def shift(x, lam, delta):
    """x_lambda = N(x - lambda * Delta). lambda = 0 is plain bridging, 1 is full correction."""
    if lam == 0:
        return x
    return l2n(x - lam * delta)


def center(x, mu):
    """C3-style collapse: subtract the modality's own mean (from training data), renormalize."""
    return l2n(x - mu)
