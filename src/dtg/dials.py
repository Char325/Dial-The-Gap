"""E2b dials: corrections that act on more than the mean offset.

Every dial is fitted per modality on TRAINING data only (the projected training items of that
modality and their anchor captions) and has a strength lam in [0, 1]; lam = 0 leaves vectors as they are.

  mean   x -> N(x - lam * Delta)                       E2's dial (Delta = mean of x - z over training pairs)
  cov    x -> N((1 - lam) x + lam * T(x))              CORAL: T(x) = mu_T + C_T^(1/2) C_x^(-1/2) (x - mu_x),
                                                        moves the whole cloud's mean AND shape onto the captions'
  proj   x -> N(x - lam * (mu_x + U U^T (x - mu_x)))   removes the modality's own mean and its top-k principal
                                                        directions ("all-but-the-top", Mu & Viswanath 2018);
                                                        k = 0 is C3 centering

With A = I, cov reduces to x - lam (mu_x - mu_T), which is the mean dial: cov is "mean + shape".
Covariances are shrunk towards a multiple of the identity (SHRINK) so that C_x^(-1/2) stays stable.
"""
import numpy as np

from .heads import l2n

SHRINK = 0.1          # C <- (1 - SHRINK) C + SHRINK * (tr C / d) I


def moments(x, rows=None, chunk=65536):
    """Mean and shrunk covariance of x (or of x[rows], without copying all of it at once)."""
    rows = np.arange(len(x)) if rows is None else rows
    mu = np.zeros(x.shape[1])
    for s in range(0, len(rows), chunk):
        mu += x[rows[s:s + chunk]].sum(0, dtype=np.float64)
    mu /= len(rows)
    c = np.zeros((x.shape[1], x.shape[1]))
    for s in range(0, len(rows), chunk):
        d = x[rows[s:s + chunk]].astype(np.float64) - mu
        c += d.T @ d
    c /= len(rows)
    return mu, (1 - SHRINK) * c + SHRINK * np.trace(c) / len(c) * np.eye(len(c))


def _sqrt_pair(c):
    w, v = np.linalg.eigh(c)
    w = np.clip(w, 1e-12, None)
    return (v * np.sqrt(w)) @ v.T, (v / np.sqrt(w)) @ v.T


def fit(x_items, caption_moments, delta, ks=(1, 3, 10, 30)):
    """All dial parameters for one modality (one encoder, one seed).
    x_items: projected training items; caption_moments: moments() of their anchor captions."""
    mu_x, c_x = moments(x_items)
    mu_t, c_t = caption_moments
    s_t, _ = _sqrt_pair(c_t)
    _, w_x = _sqrt_pair(c_x)
    evals, evecs = np.linalg.eigh(c_x)
    order = np.argsort(evals)[::-1]
    return {"delta": np.asarray(delta, np.float32),
            "mu_x": mu_x.astype(np.float32), "mu_t": mu_t.astype(np.float32),
            "A": (w_x @ s_t).astype(np.float32),                      # row form: (x - mu_x) @ A
            "U": {k: evecs[:, order[:k]].astype(np.float32) for k in ks}}


def apply(x, P, dial, lam, k=None):
    """Apply one dial at strength lam to unit vectors x (rows)."""
    if lam == 0:
        return x
    if dial == "mean":
        return l2n(x - lam * P["delta"])
    if dial == "cov":
        t = P["mu_t"] + (x - P["mu_x"]) @ P["A"]
        return l2n((1 - lam) * x + lam * t)
    if dial == "proj":
        d = x - P["mu_x"]
        remove = P["mu_x"] + (d @ P["U"][k]) @ P["U"][k].T if k else P["mu_x"]
        return l2n(x - lam * remove)
    raise ValueError(dial)
