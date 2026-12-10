"""E4: margin check.

Check 1 (needs only the VGG embeddings): for query-only correction, do rank flips
concentrate where the shift is large relative to the margin?
  margin m_i = sim(true partner) - K-th best wrong similarity; m_i >= 0  <=>  hit@K.
  Query-only shift changes the score of candidate j by -lam * Delta . c_j, so the margin
  against the K-th competitor changes by  delta_i = -lam * Delta . (c_i - c_j).
  (Renormalizing a query scales all its scores equally, so ranking is unaffected.)

Check 2 (needs the COCO/Clotho manifests): do caption-proxy margins match the true VGG
margins? Compares quantiles of m for VGG against three stand-ins.

  python eval_e4.py --proj data/emb/proj.pt \
      --img-train out_image.npy --img-cap out_coco_clip.npy \
      --aud-train out_audio.npy --aud-cap out_clotho_clap.npy \
      --test-img out_vgg_img.npy --test-aud out_vgg_audio.npy \
      --img-manifest data/coco/captions.csv --aud-manifest data/clotho/captions.csv
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from helpers import add_common_args, load, load_heads, proj, setup, shift

p = add_common_args(argparse.ArgumentParser())
p.add_argument("--img-manifest", default=None, help="COCO captions.csv (enables check 2)")
p.add_argument("--aud-manifest", default=None, help="Clotho captions.csv (enables check 2)")
p.add_argument("--metric", default="R@10", help="hit definition, e.g. R@10 or R@50")
p.add_argument("--lams", type=float, nargs="+", default=[0.5, 1.0])
p.add_argument("--bins", type=int, default=5)
p.add_argument("--pool", type=int, default=None, help="stand-in pool size (default: number of test clips)")
p.add_argument("--draws", type=int, default=5)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

K = int(a.metric.split("@")[1])
x, y, _, d = setup(a)
M = len(x)
print(f"{M} test clips, hit = {a.metric}\n")


def margins(q, c):
    """m = sim(true partner) - K-th best wrong sim (m >= 0 <=> hit@K); also the K-th competitor's index."""
    sims = q @ c.T
    diag = sims.diag().clone()
    w = sims.clone()
    w.fill_diagonal_(-float("inf"))
    top = w.topk(K, dim=1)
    return diag - top.values[:, -1], top.indices[:, -1]


# ======================= check 1: where do flips happen? =======================
dir_src = {"i2a": (x, y, d["dA"]), "a2i": (y, x, d["dB"])}


def bin_table(name, grp, flip, pflip, m, delta):
    idx = grp.nonzero().squeeze(1)
    if len(idx) < a.bins:
        print(f"  {name}: only {len(idx)} queries, skipped")
        return
    order = idx[m[idx].abs().argsort()]               # smallest |margin| first
    chunks = torch.tensor_split(order, a.bins)
    print(f"  {name} (n={len(idx)})")
    print(f"    {'bin':>3} {'n':>5} {'median|m|':>10} {'mean delta':>11} {'actual flip':>12} {'predicted flip':>15}")
    for b, ch in enumerate(chunks):
        print(f"    {b:>3} {len(ch):>5} {m[ch].abs().median().item():>10.4f} "
              f"{delta[ch].mean().item():>+11.4f} {flip[ch].mean().item():>12.3f} {pflip[ch].mean().item():>15.3f}")
    tot = flip[idx].sum().item()
    if tot > 0:
        print(f"    share of all flips in the smallest-|m| bin: {flip[chunks[0]].sum().item() / tot:.2f} "
              f"(uniform would be {1 / a.bins:.2f})")


for dname, (q0, c0, dq) in dir_src.items():
    m, j = margins(q0, c0)
    hit0 = m >= 0
    diff = c0 - c0[j]                                   # c_i - c_(K-th competitor)
    g = diff @ dq
    cosd = g / (dq.norm() * diff.norm(dim=1).clamp_min(1e-8))
    print(f"=== check 1: {dname}, query-only ===")
    print(f"hits at lam=0: {int(hit0.sum())} of {M};  mean |cos(Delta, c_i - c_j)| = {cosd.abs().mean():.3f}")
    for lam in a.lams:
        delta = -lam * g                                # first-order margin change
        m_new, _ = margins(shift(q0, dq, lam), c0)      # exact, after the real shift
        hit1 = m_new >= 0
        pred1 = (m + delta) >= 0
        lost, gained = hit0 & ~hit1, ~hit0 & hit1
        bound = 2 * lam * dq.norm().item()              # worst case: shift < half the margin
        print(f"\n lam={lam}: worst-case bound 2*lam*||Delta|| = {bound:.3f}, "
              f"median |delta| = {delta.abs().median():.4f}")
        print(f" queries with |m| <= bound (could flip in the worst case): {(m.abs() <= bound).float().mean():.3f}")
        if lost.any():
            print(f" sanity: every hit->miss has m <= bound: {bool((m[lost] <= bound).all())}")
        print(f" actual flips: lost {int(lost.sum())}, gained {int(gained.sum())};  "
              f"predicted status matches actual for {(pred1 == hit1).float().mean():.3f} of queries "
              f"(no-change baseline {(hit0 == hit1).float().mean():.3f})")
        bin_table("hits (can be lost)", hit0, lost.float(), (~pred1).float(), m, delta)
        bin_table("misses (can be gained)", ~hit0, gained.float(), pred1.float(), m, delta)
    print()

# ======================= check 2: caption-proxy vs true margins =======================
if a.img_manifest and a.aud_manifest:
    h1, h2 = load_heads(a.proj)

    def text_paired(h, items_path, caps_path, manifest):
        it, cp = proj(h, load(items_path)), proj(h, load(caps_path))
        path = pd.read_csv(manifest)["path"].astype(str)
        assert len(path) == len(it) == len(cp), f"{manifest}: {len(path)} rows vs {len(it)} / {len(cp)}"
        first = torch.from_numpy(np.flatnonzero(~path.duplicated().to_numpy()))
        res = it - cp
        return it[first], cp[first], res - res.mean(0)

    A = text_paired(h1, a.img_train, a.img_cap, a.img_manifest)
    B = text_paired(h2, a.aud_train, a.aud_cap, a.aud_manifest)
    P = a.pool or M
    assert P <= min(len(A[0]), len(B[0])), f"pool {P} exceeds unique items; lower --pool"
    s_img, s_aud = x.mean(0) - d["muA"], y.mean(0) - d["muB"]
    pred_src = {
        "i2a": dict(items=A[0], caps=A[1], dc=d["dB"], res=B[2], sq=s_img, sc=s_aud),
        "a2i": dict(items=B[0], caps=B[1], dc=d["dA"], res=A[2], sq=s_aud, sc=s_img),
    }
    levels = torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90])

    def show(dname, label, ms):
        qs = torch.stack([torch.quantile(m, levels) for m in ms]).mean(0)
        hr = float(np.mean([(m >= 0).float().mean().item() for m in ms]))
        print(f"{dname:4} {label:22} {hr:8.4f}  " + "  ".join(f"{v:+8.4f}" for v in qs))

    print("=== check 2: margin distributions (m = true partner minus K-th best wrong) ===")
    print(f"{'dir':4} {'source':22} {'hit rate':>8}  " + "  ".join(f"{'q%d' % int(l * 100):>8}" for l in levels))
    g = torch.Generator().manual_seed(a.seed)
    for dname, s in pred_src.items():
        q0, c0, _ = dir_src[dname]
        show(dname, "VGG (true)", [margins(q0, c0)[0]])
        ms = {"caption only": [], "synthetic (E3)": [], "synthetic + offset": []}
        for _ in range(a.draws):
            sel = torch.randperm(len(s["items"]), generator=g)[:P]
            qi, qc = s["items"][sel], s["caps"][sel]
            r = s["res"][torch.randint(0, len(s["res"]), (P,), generator=g)]
            ms["caption only"].append(margins(qi, qc)[0])
            ms["synthetic (E3)"].append(margins(qi, F.normalize(qc + s["dc"] + r, dim=-1))[0])
            ms["synthetic + offset"].append(margins(F.normalize(qi + s["sq"], dim=-1),
                                                    F.normalize(qc + s["dc"] + r + s["sc"], dim=-1))[0])
        for label, lst in ms.items():
            show(dname, label, lst)
        print()
else:
    print("check 2 skipped (pass --img-manifest and --aud-manifest to enable it)")