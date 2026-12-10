"""E1: emergent image<->audio retrieval for methods 1-3, with gap numbers next to results.

  1. plain bridging                (lambda = 0)
  2. anchor-shift, both modalities (lambda = --lam, default 1.0 = full correction)
  3. per-modality centering        (C3-style, subtract each modality's own train mean)

With --labels (class id per test clip, same row order as the test files) the table
also reports cls@k: whether any of the top k results, excluding the exact partner,
is in the same class as the query.

  python eval_e1.py --proj data/emb/proj.pt \
      --img-train out_image.npy --img-cap out_coco_clip.npy \
      --aud-train out_audio.npy --aud-cap out_clotho_clap.npy \
      --test-img out_vgg_img.npy --test-aud out_vgg_audio.npy \
      --labels data/emb/vgg_labels.npy
"""
import argparse
import csv

import torch
import torch.nn.functional as F

from helpers import add_common_args, print_gap, recall, setup, shift

p = add_common_args(argparse.ArgumentParser())
p.add_argument("--lam", type=float, default=1.0, help="strength for method 2")
p.add_argument("--out-csv", default="results_e1.csv")
a = p.parse_args()

x, y, labels, d = setup(a)
M = len(x)
print_gap(d)
print(f"{M} test clips, chance exact R@1 = {1 / M:.5f}")

if labels is not None:
    assert len(labels) == M, f"labels has {len(labels)} entries but there are {M} test clips"
    counts = torch.bincount(labels)
    lonely = int((counts[labels] == 1).sum())
    print(f"{len(labels.unique())} classes; {lonely} clips have no same-class partner "
          f"(they cannot score on cls@k)")
print()

methods = {
    "1 plain (lam=0)": (x, y),
    f"2 anchor-shift (lam={a.lam})": (shift(x, d["dA"], a.lam), shift(y, d["dB"], a.lam)),
    "3 centering": (F.normalize(x - d["muA"], dim=-1), F.normalize(y - d["muB"], dim=-1)),
}

rows = []
for name, (xm, ym) in methods.items():
    for direction, (q, c) in {"i2a": (xm, ym), "a2i": (ym, xm)}.items():
        rows.append({"method": name, "direction": direction, **recall(q, c, a.ks, labels)})

keys = [k for k in rows[0] if k not in ("method", "direction")]
head = f"{'method':26} {'dir':4}  " + "  ".join(f"{k:>7}" for k in keys)
print(head)
print("-" * len(head))
for r in rows:
    print(f"{r['method']:26} {r['direction']:4}  " + "  ".join(f"{r[k]:7.4f}" for k in keys))

with open(a.out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"\nsaved {a.out_csv}")