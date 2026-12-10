"""E5: what is a bridge worth in directly paired image-audio examples?

Cross-fit on the VGG clips: split them into two equal halves, train on one half and test on
the other, then swap (and repeat for several random splits). For each n (number of direct
image-audio pairs taken from the training half) compare, on the SAME test half:

  direct      heads trained from scratch on n pairs (InfoNCE)
  bridged+n   the text-trained bridged heads (proj.pt) fine-tuned on the same n pairs
  bridged     zero-shot references, no VGG pairs used: plain (lam=0) and anchor-shift (lam=--lam)

N* = the n at which the direct model's mean score reaches the bridged zero-shot score
(linear interpolation in log n between the n values tried).

Splits:
  default        random halves; train and test clips share classes
  --class-split  whole classes go to one half, so test clips come from classes the models
                 never saw pairs for (needs --labels). Folds are trimmed at random to the
                 same size.

Notes: the test half is about M/2 clips, so numbers are NOT comparable with E1/E2 (2976
clips) or across split types; the bridged references are recomputed on the same halves, so
compare N* and leads, not absolute scores. Training hyperparameters are fixed in advance and
not tuned on the test half. The largest n is the training half.

  python eval_e5.py --proj data/emb/proj.pt \
      --img-train out_image.npy --img-cap out_coco_clip.npy \
      --aud-train out_audio.npy --aud-cap out_clotho_clap.npy \
      --test-img out_vgg_img.npy --test-aud out_vgg_audio.npy \
      --labels data/emb/vgg_labels.npy --out-csv results_e5_base.csv
"""
import argparse
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from helpers import add_common_args, load, load_heads, proj, recall, setup, shift

p = add_common_args(argparse.ArgumentParser())
p.add_argument("--ns", type=int, nargs="+", default=[10, 30, 100, 200, 300, 500, 1000],
               help="numbers of direct pairs; the full training half is always added")
p.add_argument("--reps", type=int, default=3, help="random 2-fold splits (runs = 2 * reps)")
p.add_argument("--class-split", action="store_true",
               help="split by class so test classes are unseen in training (needs --labels)")
p.add_argument("--steps", type=int, default=300, help="optimizer steps, direct model")
p.add_argument("--lr", type=float, default=1e-3, help="learning rate, direct model")
p.add_argument("--ft-steps", type=int, default=100, help="optimizer steps, fine-tuning")
p.add_argument("--ft-lr", type=float, default=1e-4, help="learning rate, fine-tuning")
p.add_argument("--wd", type=float, default=1e-2)
p.add_argument("--bs", type=int, default=256)
p.add_argument("--tau", type=float, default=0.07, help="InfoNCE temperature")
p.add_argument("--lam", type=float, default=1.0, help="strength for the corrected bridged reference")
p.add_argument("--headline", default=None, help="metric for the tables (default cls@10 if labels, else R@10)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out-csv", default="results_e5_class-split.csv")
a = p.parse_args()

_, _, labels, d = setup(a)            # d: gap estimates from the text-paired data; labels if given
if a.class_split and labels is None:
    raise SystemExit("--class-split needs --labels")
h1, h2 = load_heads(a.proj)           # bridged heads, trained on text only
xr, yr = load(a.test_img), load(a.test_aud)     # VGG vectors (unit length), same row order
M = len(xr)
d1, d2 = h1[0].in_features, h2[0].in_features
hid, dim = h1[0].out_features, h1[2].out_features
split_name = "class" if a.class_split else "random"

# ---------------- build the splits ----------------
splits = []
for rep in range(a.reps):
    g = torch.Generator().manual_seed(a.seed + rep)
    if a.class_split:
        classes = labels.unique()
        classes = classes[torch.randperm(len(classes), generator=g)]
        parts = [[], []]
        for c in classes.tolist():                           # add each class to the smaller half
            members = (labels == c).nonzero().squeeze(1).tolist()
            parts[0 if len(parts[0]) <= len(parts[1]) else 1].extend(members)
        folds = [torch.tensor(v) for v in parts]
    else:
        perm = torch.randperm(M, generator=g)
        folds = [perm[: M // 2], perm[M // 2: 2 * (M // 2)]]
    splits.append((rep, g, folds))
half = min(len(f) for _, _, folds in splits for f in folds)

ns = sorted({n for n in a.ns if 2 <= n < half} | {half})
dropped = [n for n in a.ns if n >= half]
if dropped:
    print(f"note: n={dropped} not below the training half ({half}); using the full half instead")
mode = "class-disjoint (whole classes in one half)" if a.class_split else "random halves"
print(f"{M} clips -> training half {half}, test half {half} (chance exact R@1 = {1 / half:.5f}); split: {mode}")
print(f"n values: {ns}; {a.reps} splits x 2 folds = {2 * a.reps} runs\n")


def mlp(d_in):
    return nn.Sequential(nn.Linear(d_in, hid), nn.GELU(), nn.Linear(hid, dim))


def infonce(za, zb):
    logits = za @ zb.T / a.tau
    t = torch.arange(len(za))
    return 0.5 * (F.cross_entropy(logits, t) + F.cross_entropy(logits.T, t))


def train(hA, hB, xa, ya, steps, lr, gen):
    opt = torch.optim.AdamW(list(hA.parameters()) + list(hB.parameters()), lr=lr, weight_decay=a.wd)
    n = len(xa)
    for _ in range(steps):
        idx = torch.randperm(n, generator=gen)[: min(a.bs, n)]
        loss = infonce(F.normalize(hA(xa[idx]), dim=-1), F.normalize(hB(ya[idx]), dim=-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return hA.eval(), hB.eval()


def evaluate(hA, hB, idx, corrected):
    x, y = proj(hA, xr[idx]), proj(hB, yr[idx])
    if corrected:
        x, y = shift(x, d["dA"], a.lam), shift(y, d["dB"], a.lam)
    lab = labels[idx] if labels is not None else None
    return {"i2a": recall(x, y, a.ks, lab), "a2i": recall(y, x, a.ks, lab)}


rows = []


def add(run, rep, fold, model, n, res):
    for direction, r in res.items():
        rows.append(dict(run=run, rep=rep, fold=fold, split=split_name, model=model, n=n,
                         direction=direction, **r))


run, lonely_max = 0, 0
for rep, g, folds in splits:
    if a.class_split:                      # trim both halves at random to exactly `half` clips
        folds = [v[torch.randperm(len(v), generator=g)[:half]] for v in folds]
    for f in range(2):
        tr, te = folds[f], folds[1 - f]
        if labels is not None:
            cnt = torch.bincount(labels[te])
            lonely_max = max(lonely_max, int((cnt[labels[te]] == 1).sum()))
        order = tr[torch.randperm(len(tr), generator=g)]      # nested subsets: first n of this order
        add(run, rep, f, "bridged (plain)", 0, evaluate(h1, h2, te, False))
        add(run, rep, f, "bridged (corrected)", 0, evaluate(h1, h2, te, True))
        for n in ns:
            idx = order[:n]
            torch.manual_seed(a.seed + 1000 * run + n)
            hA, hB = train(mlp(d1), mlp(d2), xr[idx], yr[idx], a.steps, a.lr, g)
            add(run, rep, f, "direct", n, evaluate(hA, hB, te, False))
            hA, hB = train(copy.deepcopy(h1), copy.deepcopy(h2), xr[idx], yr[idx], a.ft_steps, a.ft_lr, g)
            add(run, rep, f, "bridged+n", n, evaluate(hA, hB, te, False))
        print(f"run {run + 1}/{2 * a.reps} done", end="\r")
        run += 1
print()
if a.class_split:
    print(f"class split: at most {lonely_max} test clips had no same-class partner "
          f"(they cannot score on cls@k)\n")

df = pd.DataFrame(rows)
keys = [c for c in df.columns if c.startswith(("R@", "cls@"))]
hl = a.headline or ("cls@10" if labels is not None else "R@10")
assert hl in keys, f"headline {hl} not in {keys}"
R = df["run"].nunique()


def fmt(v):
    return f"{np.mean(v):.4f} +- {np.std(v, ddof=1):.4f}"


def n_star(ns_, vals, target):
    if vals[0] >= target:
        return f"< {ns_[0]}"
    for i in range(1, len(ns_)):
        if vals[i] >= target:
            f = (target - vals[i - 1]) / (vals[i] - vals[i - 1])
            lg = np.log(ns_[i - 1]) + f * (np.log(ns_[i]) - np.log(ns_[i - 1]))
            return f"~{int(round(np.exp(lg)))}"
    return f"> {ns_[-1]}"


for dr in ("i2a", "a2i"):
    t = df[df.direction == dr].sort_values(["run", "n"])
    col = lambda m, n: t[(t.model == m) & (t.n == n)][hl].to_numpy()
    plain, corr = col("bridged (plain)", 0), col("bridged (corrected)", 0)
    print(f"=== {dr}, {hl} (mean +- std over {R} runs, test half = {half} clips, {split_name} split) ===")
    print(f"bridged zero-shot, plain     : {fmt(plain)}")
    print(f"bridged zero-shot, corrected : {fmt(corr)}  (lam={a.lam})")
    print(f"{'n':>6}  {'direct':>16}  {'bridged+n':>16}  bridged+n > direct")
    means_direct, wins = [], 0
    for n in ns:
        dv, bv = col("direct", n), col("bridged+n", n)
        means_direct.append(dv.mean())
        wins += bv.mean() > dv.mean()
        print(f"{n:>6}  {fmt(dv):>16}  {fmt(bv):>16}  {int((bv > dv).sum())}/{R} runs")
    print(f"bridged+n has the higher mean at {wins} of {len(ns)} values of n")
    print(f"N* (direct reaches plain bridging)     : {n_star(ns, means_direct, plain.mean())}")
    print(f"N* (direct reaches corrected bridging) : {n_star(ns, means_direct, corr.mean())}")
    print()

print("N* is interpolated in log n between a few points, so treat it as a rough range.")
df.to_csv(a.out_csv, index=False)
print(f"saved {a.out_csv} (all metrics, every run)")