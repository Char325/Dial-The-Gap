"""E2: gap dial and asymmetry.

Sweeps lambda under three conditions, for both retrieval directions:
  query-only      shift only the query modality
  candidate-only  shift only the candidate modality
  both            shift both (what E1 method 2 does)

The query modality of i2a is image (gap Delta_A); of a2i it is audio (Delta_B).
Reports each metric plus the change from lambda=0 (plain bridging) for a headline
metric, with a paired bootstrap 95% CI over queries.

Report the whole curve. Do not pick the best lambda on this test set.

  python eval_e2.py --proj data/emb/proj.pt \
      --img-train out_image.npy --img-cap out_coco_clip.npy \
      --aud-train out_audio.npy --aud-cap out_clotho_clap.npy \
      --test-img out_vgg_img.npy --test-aud out_vgg_audio.npy \
      --labels data/emb/vgg_labels.npy
"""
import argparse
import csv

import torch

from helpers import add_common_args, print_gap, setup, shift

p = add_common_args(argparse.ArgumentParser())
p.add_argument("--lams", type=float, nargs="+",
               default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
p.add_argument("--headline", default=None,
               help="metric for deltas and CIs (default cls@10 if labels, else R@10)")
p.add_argument("--boot", type=int, default=1000, help="bootstrap resamples")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out-csv", default="results_e2.csv")
a = p.parse_args()

x, y, labels, d = setup(a)
M = len(x)
print_gap(d)
headline = a.headline or ("cls@10" if labels is not None else "R@10")
print(f"{M} test clips, chance exact R@1 = {1 / M:.5f}, headline metric = {headline}\n")


def per_query(q, c):
    """Per-query 0/1 hit indicators for every metric (so we can bootstrap)."""
    sims = q @ c.T
    rank = (sims > sims.diag()[:, None]).sum(1)
    out = {f"R@{k}": (rank < k).float() for k in a.ks}
    if labels is not None:
        s2 = sims.clone()
        s2.fill_diagonal_(-float("inf"))
        top = s2.topk(max(a.ks), dim=1).indices
        match = labels[top] == labels[:, None]
        for k in a.ks:
            out[f"cls@{k}"] = match[:, :k].any(1).float()
    return out


# which gap vector applies to the query side and to the candidate side
directions = {
    "i2a": dict(q=x, c=y, dq=d["dA"], dc=d["dB"]),
    "a2i": dict(q=y, c=x, dq=d["dB"], dc=d["dA"]),
}
conditions = {"query-only": (1, 0), "candidate-only": (0, 1), "both": (1, 1)}

g = torch.Generator().manual_seed(a.seed)
idx = torch.randint(0, M, (a.boot, M), generator=g)   # same resamples for every comparison

rows = []
for dname, dd in directions.items():
    base = per_query(dd["q"], dd["c"])                 # lambda = 0, plain bridging
    keys = list(base.keys())
    assert headline in keys, f"headline {headline} not in {keys}"
    print(f"=== {dname} ===")
    head = (f"{'condition':15} {'lam':>5}  " + "  ".join(f"{k:>7}" for k in keys)
            + f"   d{headline} [95% CI]")
    print(head)
    print("-" * len(head))
    for cname, (sq, sc) in conditions.items():
        for lam in a.lams:
            qm = shift(dd["q"], dd["dq"], lam) if sq else dd["q"]
            cm = shift(dd["c"], dd["dc"], lam) if sc else dd["c"]
            pq = per_query(qm, cm)
            means = {k: v.mean().item() for k, v in pq.items()}
            diff = (pq[headline] - base[headline])
            boots = diff[idx].mean(1)
            dm = diff.mean().item()
            lo, hi = torch.quantile(boots, 0.025).item(), torch.quantile(boots, 0.975).item()
            print(f"{cname:15} {lam:5.2f}  " + "  ".join(f"{means[k]:7.4f}" for k in keys)
                  + f"   {dm:+.4f} [{lo:+.4f}, {hi:+.4f}]")
            rows.append({"direction": dname, "condition": cname, "lam": lam, **means,
                         f"d_{headline}": dm, "ci_lo": lo, "ci_hi": hi})
        print()

with open(a.out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"saved {a.out_csv}")