"""Zero-shot image<->audio retrieval through the text-trained projectors (lambda = 0).

  python eval_zeroshot.py --proj data/emb/proj.pt \
      --test-img data/emb/vgg_img_clip.npy --test-aud data/emb/vgg_aud_clap.npy \
      --labels data/emb/vgg_labels.npy

--test-img / --test-aud: raw CLIP image / CLAP audio vectors, SAME row order
                         (row i of each is the same clip).
--labels (optional):     class id per clip, for class-level recall.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--proj", required=True)
p.add_argument("--test-img", required=True)
p.add_argument("--test-aud", required=True)
p.add_argument("--labels", default=None)
p.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
a = p.parse_args()


def mlp(d_in, hidden, dim):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, dim))


ck = torch.load(a.proj, map_location="cpu")
h1 = mlp(ck["d1"], ck["hidden"], ck["dim"])
h2 = mlp(ck["d2"], ck["hidden"], ck["dim"])
h1.load_state_dict(ck["h1"])
h2.load_state_dict(ck["h2"])
h1.eval()
h2.eval()


def load(path):
    return F.normalize(torch.from_numpy(np.load(path).astype(np.float32)), dim=-1)


with torch.no_grad():
    x = F.normalize(h1(load(a.test_img)), dim=-1)   # images in shared space
    y = F.normalize(h2(load(a.test_aud)), dim=-1)   # audio in shared space

assert len(x) == len(y), "image/audio counts differ"
labels = torch.from_numpy(np.load(a.labels)) if a.labels else None
M = len(x)
print(f"{M} test clips" + (f", {len(labels.unique())} classes" if labels is not None else ""))
print(f"chance exact R@1 = {1 / M:.5f}\n")


def recall(q, c):
    sims = q @ c.T                                   # row i = query i vs all candidates
    rank = (sims > sims.diag()[:, None]).sum(1)      # how many candidates beat the true partner
    out = {f"R@{k}": (rank < k).float().mean().item() for k in a.ks}
    if labels is not None:
        s2 = sims.clone()
        s2.fill_diagonal_(-float("inf"))             # drop the exact partner
        top = s2.topk(max(a.ks), dim=1).indices
        match = labels[top] == labels[:, None]
        for k in a.ks:
            out[f"cls@{k}"] = match[:, :k].any(1).float().mean().item()
    return out


for name, (q, c) in {"image -> audio": (x, y), "audio -> image": (y, x)}.items():
    res = recall(q, c)
    print(f"{name}:  " + "  ".join(f"{k}={v:.4f}" for k, v in res.items()))