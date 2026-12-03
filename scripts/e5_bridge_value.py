"""E5a: what is the bridge worth? Recall of direct image-audio heads trained on n real pairs, and of the
bridge fine-tuned on n pairs ("bridge + n"), against the bridge with zero pairs. Estimates N*.

Implements docs/E5_PREREGISTRATION.md. Pairs come from the E5 pool (VGGSound train shards, split from the
holdout by YouTube ID, src/dtg/fresh.py). For each seed the n pairs are the first n of one fixed shuffle
of the pool, so smaller sets are nested in larger ones. Evaluated without CSLS on two sets:
  vggsound_test   the test split used in E1-E4 (pools as in E1)
  fresh           the E5 holdout (3,000 clips nobody has evaluated on)

Output: $DTG_DATA/runs/results/e5a/  (e5a_runs.csv, e5a_nstar.csv, figs/e5a_recall_vs_n.png)
Usage:  python scripts/e5_bridge_value.py            (needs encoded shards; GPU optional)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtg import fresh                                                   # noqa: E402
from dtg.bridge import Store                                            # noqa: E402
from dtg.config import load_config                                      # noqa: E402
from dtg.heads import project, train_pair_heads                         # noqa: E402
from dtg.leakage import load_split                                      # noqa: E402
from dtg.retrieval import evaluate_direction, make_pools                # noqa: E402

STEPS_SCRATCH, LR_SCRATCH = 2000, 1e-3     # direct heads from scratch
STEPS_FT, LR_FT = 1000, 1e-4               # bridge + n: fine-tune the bridge heads
BATCH = 256
METRIC = "R@10"


def recall(img, aud, pools, ks):
    out = {}
    for direction, (Q, C) in (("image->audio", (img, aud)), ("audio->image", (aud, img))):
        r = evaluate_direction(Q, C, pools, ks)
        out[direction] = {f"R@{k}": r[f"R@{k}"] for k in ks}
    return out


def n_star(ns, direct, bridge):
    """Smallest n where the direct curve reaches the bridge, interpolated linearly in log n."""
    for i, (n, r) in enumerate(zip(ns, direct)):
        if r >= bridge:
            if i == 0:
                return float(n), f"≤ {n}"
            n0, r0 = ns[i - 1], direct[i - 1]
            t = (bridge - r0) / (r - r0)
            v = float(np.exp(np.log(n0) + t * (np.log(n) - np.log(n0))))
            return v, f"{v:,.0f}"
    return np.nan, f"> {ns[-1]:,}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--seeds", nargs="*", type=int)
    args = p.parse_args()
    cfg = load_config(args.config)
    ev = cfg["eval"]
    ks = ev["ks"]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    out = Path(cfg["runs_dir"]) / "results" / "e5a"
    (out / "figs").mkdir(parents=True, exist_ok=True)

    S = Store(cfg)
    pool_ids = fresh.load(cfg, "pool")
    evalsets = {"vggsound_test": ("vggsound_test", load_split(cfg, "test", ev.get("leakage_threshold", 0.95))),
                "fresh": ("fresh", fresh.load(cfg, "holdout"))}
    pools = {k: make_pools(ids, ev["pool_size"], ev["n_pools"]) for k, (_, ids) in evalsets.items()}
    ns_cfg = cfg.get("e5", {}).get("ns", [10, 100, 1000, 10000, -1])
    ns = sorted({len(pool_ids) if n == -1 else n for n in ns_cfg if n == -1 or n <= len(pool_ids)})
    print(f"pool {len(pool_ids)} pairs | n = {ns} | eval: " +
          ", ".join(f"{k} {len(v[1])} clips" for k, v in evalsets.items()))
    hp = dict(cfg["heads"])

    rows = []

    def add(pair, method, n, seed, img_of, aud_of):
        for es, (source, ids) in evalsets.items():
            for direction, r in recall(img_of(source, ids), aud_of(source, ids), pools[es], ks).items():
                rows.append({"pair": pair, "method": method, "n": n, "seed": seed, "eval": es,
                             "direction": direction, **r})

    for pair, enc in cfg["encoder_pairs"].items():
        t0 = time.time()
        ei, ea = enc["image"], enc["audio"]
        idx = {k: i for i, k in enumerate(S.raw(ei, "fresh")[0])}
        ida = {k: i for i, k in enumerate(S.raw(ea, "fresh")[0])}
        XI = S.raw(ei, "fresh")[1][[idx[k] for k in pool_ids]]
        XA = S.raw(ea, "fresh")[1][[ida[k] for k in pool_ids]]

        def raw_of(e, source, ids):
            all_ids, feats = S.raw(e, source)
            ix = {k: i for i, k in enumerate(all_ids)}
            return feats[[ix[k] for k in ids]]

        for seed in seeds:
            add(pair, "bridge", 0, seed, lambda s, ids: S.test(ei, seed, ids, s), lambda s, ids: S.test(ea, seed, ids, s))
            order = np.random.default_rng(seed).permutation(len(pool_ids))
            hp["out_dim"] = S.head(ei, seed).out_dim
            for n in ns:
                sel = np.sort(order[:n])
                for method, kw in (("direct", dict(steps=STEPS_SCRATCH, lr=LR_SCRATCH)),
                                   ("bridge + n", dict(steps=STEPS_FT, lr=LR_FT, init=(S.head(ei, seed), S.head(ea, seed))))):
                    hi, ha = train_pair_heads(XI[sel], XA[sel], hp, seed, batch=BATCH, **kw)
                    add(pair, method, n, seed, lambda s, ids: project(hi, raw_of(ei, s, ids)),
                        lambda s, ids: project(ha, raw_of(ea, s, ids)))
            print(f"  {pair} seed {seed}: {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "e5a_runs.csv", index=False)

    m = df.groupby(["pair", "eval", "direction", "method", "n"], sort=False)[[f"R@{k}" for k in ks]].mean().reset_index()
    stars = []
    print(f"\n{METRIC} (mean over seeds). Bridge uses 0 image-audio pairs.")
    for (pair, es, direction), g in m.groupby(["pair", "eval", "direction"], sort=False):
        b = g[g.method == "bridge"][METRIC].iloc[0]
        d = g[g.method == "direct"].sort_values("n")
        f = g[g.method == "bridge + n"].sort_values("n")
        v, label = n_star(list(d.n), list(d[METRIC]), b)
        stars.append({"pair": pair, "eval": es, "direction": direction, f"bridge {METRIC}": b, "N*": v, "N* label": label,
                      **{f"direct n={n}": r for n, r in zip(d.n, d[METRIC])},
                      **{f"bridge+n n={n}": r for n, r in zip(f.n, f[METRIC])}})
        print(f"  {pair:20s} {es:14s} {direction:13s} bridge {b:5.2f} | direct " +
              " ".join(f"{r:5.2f}" for r in d[METRIC]) + " | bridge+n " + " ".join(f"{r:5.2f}" for r in f[METRIC]) +
              f" | N* {label}")
    print(f"  (columns: n = {ns})")
    pd.DataFrame(stars).to_csv(out / "e5a_nstar.csv", index=False)
    figure(m, out, ns)
    print(f"Saved to {out}")


def figure(m, out, ns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = m[["pair", "eval", "direction"]].drop_duplicates().values.tolist()
    cols = 4
    rows = (len(groups) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), squeeze=False)
    for ax, (pair, es, direction) in zip(axes.flat, groups):
        g = m[(m.pair == pair) & (m["eval"] == es) & (m.direction == direction)]
        b = g[g.method == "bridge"][METRIC].iloc[0]
        ax.axhline(b, color="#111", lw=2, label="bridge (0 pairs)")
        for method, c in (("direct", "#0a5cff"), ("bridge + n", "#e6261f")):
            d = g[g.method == method].sort_values("n")
            ax.plot(d.n, d[METRIC], "o-", color=c, lw=1.6, label=method)
        ax.set_xscale("log")
        ax.set_title(f"{pair}\n{es}, {direction}", fontsize=8)
        ax.set_xlabel("image-audio pairs n")
        ax.set_ylabel(METRIC)
        ax.grid(alpha=.25)
    for ax in list(axes.flat)[len(groups):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figs" / "e5a_recall_vs_n.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
