"""Shared helpers for eval_e1.py and eval_e2.py (keep this file next to them)."""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def add_common_args(p):
    p.add_argument("--proj", required=True)
    p.add_argument("--img-train", required=True, help="CLIP image vecs of text-paired images (N1,d1)")
    p.add_argument("--img-cap", required=True, help="CLIP TEXT vecs of their captions, same row order")
    p.add_argument("--aud-train", required=True, help="CLAP audio vecs of text-paired clips (N2,d2)")
    p.add_argument("--aud-cap", required=True, help="CLAP TEXT vecs of their captions, same row order")
    p.add_argument("--test-img", required=True, help="CLIP image vecs of held-out clips (M,d1)")
    p.add_argument("--test-aud", required=True, help="CLAP audio vecs, SAME row order as --test-img")
    p.add_argument("--labels", default=None, help="optional class id per test clip (M,)")
    p.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    return p


def _mlp(d_in, hidden, dim):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, dim))


def load_heads(path):
    ck = torch.load(path, map_location="cpu")
    h1 = _mlp(ck["d1"], ck["hidden"], ck["dim"])
    h2 = _mlp(ck["d2"], ck["hidden"], ck["dim"])
    h1.load_state_dict(ck["h1"])
    h2.load_state_dict(ck["h2"])
    return h1.eval(), h2.eval()


def load(path):
    return F.normalize(torch.from_numpy(np.load(path).astype(np.float32)), dim=-1)


@torch.no_grad()
def proj(h, x):
    return F.normalize(h(x), dim=-1)


def gap_stats(h, items, caps):
    """Gap in the PROJECTED space from text-paired data only.
    Delta = mean(proj(item) - proj(paired caption)); caption goes through the same head."""
    z_item, z_cap = proj(h, items), proj(h, caps)
    diff = z_item - z_cap
    return diff.mean(0), diff.var(0, unbiased=False).sum().item(), (z_item * z_cap).sum(-1).mean().item()


def shift(z, delta, lam):
    return F.normalize(z - lam * delta, dim=-1)


def recall(q, c, ks, labels=None):
    """q[i] is the query whose exact partner is c[i]."""
    sims = q @ c.T
    rank = (sims > sims.diag()[:, None]).sum(1)
    out = {f"R@{k}": (rank < k).float().mean().item() for k in ks}
    if labels is not None:
        s2 = sims.clone()
        s2.fill_diagonal_(-float("inf"))          # exclude the exact partner
        top = s2.topk(max(ks), dim=1).indices
        match = labels[top] == labels[:, None]
        for k in ks:
            out[f"cls@{k}"] = match[:, :k].any(1).float().mean().item()
    return out


def setup(a):
    """Load everything both scripts need."""
    h1, h2 = load_heads(a.proj)
    dA, trA, cosA = gap_stats(h1, load(a.img_train), load(a.img_cap))
    dB, trB, cosB = gap_stats(h2, load(a.aud_train), load(a.aud_cap))
    muA = proj(h1, load(a.img_train)).mean(0)
    muB = proj(h2, load(a.aud_train)).mean(0)
    x = proj(h1, load(a.test_img))
    y = proj(h2, load(a.test_aud))
    assert len(x) == len(y), "test image/audio counts differ"
    labels = torch.from_numpy(np.load(a.labels)) if a.labels else None
    diag = dict(dA=dA, trA=trA, cosA=cosA, dB=dB, trB=trB, cosB=cosB, muA=muA, muB=muB)
    return x, y, labels, diag


def print_gap(d):
    print("=== gap diagnostics (projected space, text-paired data) ===")
    print(f"image/CLIP : ||Delta_A||={d['dA'].norm():.4f}  trCov={d['trA']:.4f}  mean cos(img,cap)={d['cosA']:.4f}")
    print(f"audio/CLAP : ||Delta_B||={d['dB'].norm():.4f}  trCov={d['trB']:.4f}  mean cos(aud,cap)={d['cosB']:.4f}")
    print(f"gap/residual ratio (||Delta||^2 / trCov)  A: {d['dA'].norm() ** 2 / d['trA']:.3f}   "
          f"B: {d['dB'].norm() ** 2 / d['trB']:.3f}\n")