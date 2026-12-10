"""E3: predict the effect of gap correction from text-paired data alone, then test on VGG.

PREDICTED (uses COCO / Clotho only, no image-audio pairs):
  For each direction, build a stand-in retrieval task. Queries are real items of the
  query modality, the correct partner is the item's own caption, and candidates are
  captions turned into candidate-modality vectors with the additive model
      candidate = caption + gap_of_candidate_modality + residual,
  using the other modality's measured gap and resampled residuals. Apply the same
  lambda shift and record the change in recall from lambda = 0.

  --clustered: build each stand-in pool from groups of look-alike items (an anchor plus
  its nearest unused neighbours in caption space, --group-size per group), the way the VGG
  test set has up to 10 similar clips per class. Group size and pool size are fixed from
  how the test set was built; do not tune them to match the real hit rate.

PREDICTED, DATASET-SHIFTED (diagnostic):
  Same simulation, but queries and candidates are first moved by the offset between
  the VGG mean and the training mean of their modality (s = VGG mean - train mean).
  The correction still uses the training gap Delta. This uses unlabeled VGG vectors, so it
  is NOT text-paired-data-only; it only asks whether dataset offset explains the miss.
  Both predictions use identical random draws, so they are directly comparable.

OBSERVED: the same grid on the held-out VGG pairs, with paired bootstrap CIs.

Reports the lambda=0 hit rate (real vs stand-in), then sign accuracy and Spearman
correlation for both predictions. Compare sign and rank, not absolute size.
Use --check-only to print just the domain-shift numbers.

  python eval_e3.py --proj data/emb/proj.pt \
      --img-train out_image.npy --img-cap out_coco_clip.npy \
      --aud-train out_audio.npy --aud-cap out_clotho_clap.npy \
      --test-img out_vgg_img.npy --test-aud out_vgg_audio.npy \
      --img-manifest data/coco/captions.csv --aud-manifest data/clotho/captions.csv \
      --clustered --out-csv results_e3_clustered.csv
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from helpers import add_common_args, load, load_heads, proj, setup, shift

p = add_common_args(argparse.ArgumentParser())
p.add_argument("--img-manifest", required=True,
               help="COCO captions.csv with a `path` column, rows aligned with --img-train/--img-cap")
p.add_argument("--aud-manifest", required=True,
               help="Clotho captions.csv with a `path` column, rows aligned with --aud-train/--aud-cap")
p.add_argument("--lams", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
p.add_argument("--metric", default="R@10", help="exact-match recall to predict, e.g. R@5 or R@10")
p.add_argument("--pool", type=int, default=None, help="stand-in pool size (default: number of test clips)")
p.add_argument("--draws", type=int, default=10, help="random pools / residual draws for the prediction")
p.add_argument("--clustered", action="store_true",
               help="build stand-in pools from groups of look-alike items instead of random items")
p.add_argument("--group-size", type=int, default=10,
               help="items per look-alike group (VGG test set: up to 10 clips per class)")
p.add_argument("--boot", type=int, default=1000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no-cand-resid", action="store_true",
               help="ablation: synthetic candidates get the gap but no residual")
p.add_argument("--check-only", action="store_true",
               help="print the domain-shift check and exit")
p.add_argument("--out-csv", default="results_e3.csv")
a = p.parse_args()

K = int(a.metric.split("@")[1])
x, y, _, d = setup(a)          # observed side: projected VGG vectors and the gap estimates

# ---- domain-shift check: does VGG sit where the training data sat? ----
s_img = x.mean(0) - d["muA"]   # dataset offset, image modality (VGG frames vs COCO)
s_aud = y.mean(0) - d["muB"]   # dataset offset, audio modality (VGG audio vs Clotho)
print("=== domain-shift check (projected space) ===")
for name, s, delta in [("image", s_img, d["dA"]), ("audio", s_aud, d["dB"])]:
    cos = (s @ delta / (s.norm() * delta.norm())).item()
    print(f"{name}: ||VGG mean - train mean||={s.norm():.3f}  "
          f"||Delta||={delta.norm():.3f}  cos(shift, Delta)={cos:+.3f}")
print()
if a.check_only:
    raise SystemExit

M = len(x)
P = a.pool or M
h1, h2 = load_heads(a.proj)


def text_paired(h, items_path, caps_path, manifest):
    """One row per unique item (first caption), plus residuals over all rows."""
    it, cp = proj(h, load(items_path)), proj(h, load(caps_path))
    path = pd.read_csv(manifest)["path"].astype(str)
    assert len(path) == len(it) == len(cp), (
        f"{manifest} has {len(path)} rows but embeddings have {len(it)} / {len(cp)}")
    first = torch.from_numpy(np.flatnonzero(~path.duplicated().to_numpy()))
    res = it - cp
    res = res - res.mean(0)                # what is left after removing the gap
    return it[first], cp[first], res


A = text_paired(h1, a.img_train, a.img_cap, a.img_manifest)   # image side
B = text_paired(h2, a.aud_train, a.aud_cap, a.aud_manifest)   # audio side
assert P <= min(len(A[0]), len(B[0])), (
    f"pool {P} exceeds unique items (COCO {len(A[0])}, Clotho {len(B[0])}); lower --pool")
mode = (f"clustered pools (groups of {a.group_size}, about {-(-P // a.group_size)} groups)"
        if a.clustered else "random pools")
print(f"pool size {P}, {a.draws} draws, metric {a.metric}, {mode}\n")


def hit(q, c):
    """Per-query 0/1: is the exact partner (row i of c) in the top K?"""
    sims = q @ c.T
    rank = (sims > sims.diag()[:, None]).sum(1)
    return (rank < K).float()


def clustered_pool(sims, n_pool, group, gen):
    """Indices of a pool made of look-alike groups: a random anchor plus its nearest
    unused neighbours (by caption similarity), repeated until the pool is full."""
    N = sims.shape[0]
    used = torch.zeros(N, dtype=torch.bool)
    pool = []
    for anchor in torch.randperm(N, generator=gen).tolist():
        if len(pool) >= n_pool:
            break
        if used[anchor]:
            continue
        s = sims[anchor].clone()
        s[used] = -float("inf")
        s[anchor] = float("inf")                       # anchor first
        idx = s.topk(min(group, n_pool - len(pool))).indices
        used[idx] = True
        pool.extend(idx.tolist())
    return torch.tensor(pool)


conds = {"query-only": (1, 0), "candidate-only": (0, 1), "both": (1, 1)}

# ---------------- predicted (text-paired data; plus a dataset-shifted variant) ----------------
# sq / sc: dataset offset of the query / candidate modality
pred_src = {
    "i2a": dict(items=A[0], caps=A[1], dq=d["dA"], dc=d["dB"], res=B[2], sq=s_img, sc=s_aud),
    "a2i": dict(items=B[0], caps=B[1], dq=d["dB"], dc=d["dA"], res=A[2], sq=s_aud, sc=s_img),
}
g = torch.Generator().manual_seed(a.seed)
pred = {"plain": {}, "shifted": {}}
h0 = {}                                                # lambda=0 hit rate of the stand-in
for dname, s in pred_src.items():
    cap_sims = (s["caps"] @ s["caps"].T) if a.clustered else None
    for _ in range(a.draws):
        if a.clustered:
            sel = clustered_pool(cap_sims, P, a.group_size, g)
        else:
            sel = torch.randperm(len(s["items"]), generator=g)[:P]
        qi, qc = s["items"][sel], s["caps"][sel]
        r = 0 if a.no_cand_resid else s["res"][torch.randint(0, len(s["res"]), (len(sel),), generator=g)]
        for tag, on in (("plain", False), ("shifted", True)):
            q0 = F.normalize(qi + s["sq"], dim=-1) if on else qi
            cand = F.normalize(qc + s["dc"] + r + (s["sc"] if on else 0), dim=-1)
            base = hit(q0, cand).mean().item()
            h0.setdefault((dname, tag), []).append(base)
            for cname, (sq_, sc_) in conds.items():
                for lam in a.lams:
                    q = shift(q0, s["dq"], lam) if sq_ else q0
                    c = shift(cand, s["dc"], lam) if sc_ else cand
                    pred[tag].setdefault((dname, cname, lam), []).append(
                        hit(q, c).mean().item() - base)

# ---------------- observed (held-out VGG pairs) ----------------
obs_src = {"i2a": (x, y, d["dA"], d["dB"]), "a2i": (y, x, d["dB"], d["dA"])}
idx = torch.randint(0, M, (a.boot, M), generator=torch.Generator().manual_seed(a.seed + 1))
rows, obs_h0 = [], {}
for dname, (q0, c0, dq, dc) in obs_src.items():
    base = hit(q0, c0)
    obs_h0[dname] = base.mean().item()
    for cname, (sq_, sc_) in conds.items():
        for lam in a.lams:
            q = shift(q0, dq, lam) if sq_ else q0
            c = shift(c0, dc, lam) if sc_ else c0
            diff = hit(q, c) - base
            boots = diff[idx].mean(1)
            key = (dname, cname, lam)
            rows.append(dict(direction=dname, condition=cname, lam=lam,
                             predicted=float(np.mean(pred["plain"][key])),
                             pred_shift=float(np.mean(pred["shifted"][key])),
                             pred_sd=float(np.std(pred["plain"][key])),
                             observed=diff.mean().item(),
                             ci_lo=torch.quantile(boots, 0.025).item(),
                             ci_hi=torch.quantile(boots, 0.975).item()))

print(f"=== lambda=0 hit rate ({a.metric}): real VGG vs stand-in ({mode}) ===")
print(f"{'dir':4} {'VGG real':>9} {'plain':>8} {'shifted':>8}")
for dn in ("i2a", "a2i"):
    print(f"{dn:4} {obs_h0[dn]:9.4f} {np.mean(h0[(dn, 'plain')]):8.4f} {np.mean(h0[(dn, 'shifted')]):8.4f}")
print()

df = pd.DataFrame(rows)
df["sign_ok"] = np.sign(df["predicted"]) == np.sign(df["observed"])
df["sign_ok_shift"] = np.sign(df["pred_shift"]) == np.sign(df["observed"])
df["decided"] = (df["ci_lo"] > 0) | (df["ci_hi"] < 0)   # observed change clearly nonzero

print(f"change in {a.metric} from lambda = 0\n")
print(df.to_string(index=False, float_format="{:.4f}".format))
print()


def summarize(t, label):
    if len(t) < 3:
        print(f"{label:28} n={len(t):3d}  (too few points)")
        return
    for tag, col, ok in (("plain  ", "predicted", "sign_ok"),
                         ("shifted", "pred_shift", "sign_ok_shift")):
        rho = t[col].rank().corr(t["observed"].rank())      # Spearman without scipy
        print(f"{label:28} {tag} n={len(t):3d}  sign correct {t[ok].mean():.2f}  spearman {rho:+.2f}")


summarize(df, "all points")
summarize(df[df["decided"]], "decided (CI excludes 0)")
for dn, t in df.groupby("direction"):
    summarize(t, f"direction {dn}")
for cn, t in df.groupby("condition"):
    summarize(t, f"condition {cn}")

df.to_csv(a.out_csv, index=False)
print(f"\nsaved {a.out_csv}")