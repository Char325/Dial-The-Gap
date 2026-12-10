"""Train the two projectors (C-MCR, vanilla inter-MCR step) on caption text only.

The same caption goes through CLIP's text tower and CLAP's text tower. h1 maps
the CLIP vector and h2 maps the CLAP vector into one shared space, and InfoNCE
pulls the two projections of the same caption together.

Files passed to --clip and --clap MUST be in the same caption order, e.g.
COCO captions first, then Clotho captions, in both lists.

  python train_projectors.py \
      --clip data/emb/coco_cap_clip.npy data/emb/clotho_cap_clip.npy \
      --clap data/emb/coco_cap_clap.npy data/emb/clotho_cap_clap.npy \
      --out data/emb/proj_vanilla.pt
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--clip", nargs="+", required=True)
p.add_argument("--clap", nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--dim", type=int, default=512, help="shared-space dimension")
p.add_argument("--hidden", type=int, default=1024)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--batch", type=int, default=1024)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--tau", type=float, default=0.07, help="InfoNCE temperature")
p.add_argument("--noise", type=float, default=0.0,
               help="C-MCR-style Gaussian noise std added to unit inputs (0 = vanilla)")
p.add_argument("--val-frac", type=float, default=0.05)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)

T1 = np.concatenate([np.load(f) for f in a.clip]).astype(np.float32)
T2 = np.concatenate([np.load(f) for f in a.clap]).astype(np.float32)
assert len(T1) == len(T2), f"caption count mismatch: {len(T1)} vs {len(T2)}"
print(f"{len(T1)} captions loaded")

# drop exact-duplicate captions (identical CLIP text vectors): in a batch they
# would act as false negatives for InfoNCE
_, keep = np.unique(T1, axis=0, return_index=True)
keep = np.sort(keep)
T1, T2 = T1[keep], T2[keep]
print(f"{len(T1)} unique captions after dedup")

T1 = F.normalize(torch.from_numpy(T1), dim=-1)
T2 = F.normalize(torch.from_numpy(T2), dim=-1)

perm = rng.permutation(len(T1))
n_val = int(len(T1) * a.val_frac)
val_idx, tr_idx = perm[:n_val], perm[n_val:]
V1, V2 = T1[val_idx], T2[val_idx]
X1, X2 = T1[tr_idx], T2[tr_idx]
print(f"train {len(X1)}, held-out {len(V1)}")


def mlp(d_in):
    return nn.Sequential(nn.Linear(d_in, a.hidden), nn.GELU(), nn.Linear(a.hidden, a.dim))


h1, h2 = mlp(T1.shape[1]), mlp(T2.shape[1])


def proj(h, x):
    return F.normalize(h(x), dim=-1)


def infonce(u, v):
    logits = u @ v.T / a.tau
    y = torch.arange(len(u))
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


@torch.no_grad()
def evaluate():
    u, v = proj(h1, V1), proj(h2, V2)
    sims = u @ v.T
    rank12 = (sims > sims.diag()[:, None]).sum(1)      # CLIP-side query -> CLAP side
    rank21 = (sims.T > sims.diag()[:, None]).sum(1)    # CLAP-side query -> CLIP side
    r = lambda rk, k: (rk < k).float().mean().item()
    return (f"held-out caption retrieval (pool {len(V1)}): "
            f"clip->clap R@1={r(rank12, 1):.3f} R@5={r(rank12, 5):.3f}  "
            f"clap->clip R@1={r(rank21, 1):.3f} R@5={r(rank21, 5):.3f}")


opt = torch.optim.AdamW(list(h1.parameters()) + list(h2.parameters()), lr=a.lr)

for ep in range(1, a.epochs + 1):
    order = torch.randperm(len(X1))
    total, nb = 0.0, 0
    for i in range(0, len(order), a.batch):
        idx = order[i:i + a.batch]
        if len(idx) < 2:
            continue
        x1, x2 = X1[idx], X2[idx]
        if a.noise > 0:
            x1 = F.normalize(x1 + a.noise * torch.randn_like(x1), dim=-1)
            x2 = F.normalize(x2 + a.noise * torch.randn_like(x2), dim=-1)
        loss = infonce(proj(h1, x1), proj(h2, x2))
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
        nb += 1
    if ep == 1 or ep % 5 == 0 or ep == a.epochs:
        print(f"epoch {ep:3d}  loss {total / nb:.4f}")
        print("   " + evaluate())

torch.save({"h1": h1.state_dict(), "h2": h2.state_dict(),
            "d1": T1.shape[1], "d2": T2.shape[1],
            "hidden": a.hidden, "dim": a.dim, "args": vars(a)}, a.out)
print(f"saved projectors to {a.out}")