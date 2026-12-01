"""E4: is hubness the hidden bottleneck? Implements docs/E4_PREREGISTRATION.md (commit it first).

Three parts, all run by default:
  hub     test split: recall and hubness (skew of N10, top-1% share, antihubs) for plain, the mean dial
          sweep, E2b's dials and CSLS; plus the query-side gap each setting leaves (on training data)   -> H1-H3
  pseudo  E3's training pseudo-pairs (P1, P2, and P1m if E3b's alpha file exists): hubness vs the real test -> H4
  resid   training data: how much of each item's residual r = x - z - Delta its caption predicts (ridge)  -> H5

Output: $DTG_DATA/runs/results/e4/  (e4_hub.csv, e4_pseudo.csv, e4_resid.csv, e4_verdicts.txt, figs/)
Usage:  python scripts/e4_mechanism.py [--parts hub pseudo resid]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dtg import dials                                                     # noqa: E402
from dtg.bridge import CSLS_K, Store                                      # noqa: E402
from dtg.config import load_config                                        # noqa: E402
from dtg.leakage import load_split                                        # noqa: E402
from dtg.retrieval import csls_penalty, hubness_direction, make_pools    # noqa: E402

K = 10
GAP_ITEMS, RIDGE, RIDGE_MAX, RIDGE_TRAIN = 20000, 1.0, 50000, 0.8
MEAN_LAMBDAS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4)
E2B = "proj-k30|query|0.4"


def settings():
    """(label, dial, k, mode, lam, csls). Non-CSLS rows feed H2; plain/E2B/CSLS rows feed H3."""
    s = [("plain", "mean", None, "none", 0.0, False)]
    s += [(f"mean|{m}|{l:.1f}", "mean", None, m, l, False) for m in ("query", "candidate", "both") for l in MEAN_LAMBDAS]
    s += [(E2B, "proj", 30, "query", 0.4, False), ("proj-k0|query|1.0", "proj", 0, "query", 1.0, False),
          ("cov|both|1.0", "cov", None, "both", 1.0, False),
          ("plain + CSLS", "mean", None, "none", 0.0, True), (E2B + " + CSLS", "proj", 30, "query", 0.4, True)]
    return s


def configs_of(cfg):
    out = []
    for pair, enc in cfg["encoder_pairs"].items():
        out.append((pair, enc, True))
        if enc["image"] == cfg["anchor"]:
            out.append((f"{pair} (native image)", enc, False))
    return out


def gap_items(S, enc, seed):
    """Fixed training items of one modality with their first captions, for the gap a setting leaves."""
    def compute():
        it = S.train_items(enc, seed)
        z = S.anchor_text(it["dataset"])[1]
        ok = np.flatnonzero(it["first"] >= 0)
        idx = np.sort(np.random.default_rng(0).choice(ok, size=min(GAP_ITEMS, len(ok)), replace=False))
        return it["x"][idx], z[it["first"][idx]]
    return S.get(("gap items", enc, seed), compute)


# ----------------------------------------------------------------------------- H1-H3
def part_hub(S, cfg, seeds, out):
    ev = cfg["eval"]
    ids = load_split(cfg, "test", ev.get("leakage_threshold", 0.95))
    pools = make_pools(ids, ev["pool_size"], ev["n_pools"])
    rows = []
    for name, enc, use_head in configs_of(cfg):
        t0 = time.time()
        for seed in seeds:
            iseed = seed if use_head else None
            X, Y = S.test(enc["image"], iseed, ids), S.test(enc["audio"], seed, ids)
            sides = {"image->audio": ((X, enc["image"], iseed), (Y, enc["audio"], seed)),
                     "audio->image": ((Y, enc["audio"], seed), (X, enc["image"], iseed))}
            for direction, ((Q, qe, qs), (C, ce, cs)) in sides.items():
                PQ, PC, bank = S.dials(qe, qs), S.dials(ce, cs), S.train(qe, qs)["bank"]
                gx, gz = gap_items(S, qe, qs)
                for label, dial, k, mode, lam, csls in settings():
                    lq = lam if mode in ("query", "both") else 0.0
                    lc = lam if mode in ("candidate", "both") else 0.0
                    Qs, Cs = dials.apply(Q, PQ, dial, lq, k), dials.apply(C, PC, dial, lc, k)
                    pen = csls_penalty(Cs, dials.apply(bank, PQ, dial, lq, k), CSLS_K) if csls else None
                    r = hubness_direction(Qs, Cs, pools, K, cfg["eval"]["ks"], pen)
                    gap = float(np.linalg.norm((dials.apply(gx, PQ, dial, lq, k) - gz).mean(0)))
                    rows.append({"config": name, "direction": direction, "seed": seed, "setting": label,
                                 "dial": dial, "mode": mode, "lambda": lam, "csls": csls, "query gap": gap, **r})
        print(f"  hub | {name}: {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "e4_hub.csv", index=False)
    return df


def judge_hub(df, log):
    from scipy.stats import spearmanr
    m = df.groupby(["config", "direction", "setting", "dial", "mode", "csls"], sort=False, dropna=False)[["R@10", "skew", "top1 share",
                                                                          "antihubs", "query gap"]].mean().reset_index()
    curves = m[["config", "direction"]].drop_duplicates().values.tolist()
    plain = m[m.setting == "plain"].set_index(["config", "direction"])

    log("H1  hubness exists: skew of N10 with plain retrieval (pass if > 1 on all 6 curves)")
    h1 = all(plain.loc[tuple(c), "skew"] > 1 for c in curves)
    for c in curves:
        p = plain.loc[tuple(c)]
        log(f"    {c[0]:34s} {c[1]:13s} skew {p['skew']:5.2f}  top-1% share {p['top1 share']:5.1f}%  "
            f"antihubs {p['antihubs']:5.1f}%  R@10 {p['R@10']:5.2f}")
    log(f"    -> H1 {'PASS' if h1 else 'FAIL'}")

    pts = m[(~m.csls) & (m.setting != "plain")].copy()
    base = plain.loc[list(zip(pts.config, pts.direction))]
    pts["dR"] = pts["R@10"].values - base["R@10"].values
    pts["dskew"] = pts["skew"].values - base["skew"].values
    pts["dgap"] = pts["query gap"].values - base["query gap"].values
    rho_h, rho_g = spearmanr(pts.dskew, pts.dR)[0], spearmanr(pts.dgap, pts.dR)[0]
    h2 = rho_h <= -0.5 and abs(rho_h) > abs(rho_g)
    log(f"\nH2  dials act through hubness ({len(pts)} settings × curves, no CSLS)")
    log(f"    Spearman(Δskew, ΔR@10) = {rho_h:+.3f}   (need ≤ -0.5)")
    log(f"    Spearman(Δgap,  ΔR@10) = {rho_g:+.3f}   (hubness must be stronger in absolute value)")
    log(f"    -> H2 {'PASS' if h2 else 'FAIL'}")

    log("\nH3  skew(plain + CSLS) < skew(E2b dial) < skew(plain) on ≥ 5 of 6 curves")
    ok = 0
    for c in curves:
        g = m[(m.config == c[0]) & (m.direction == c[1])].set_index("setting")["skew"]
        o = g["plain + CSLS"] < g[E2B] < g["plain"]
        ok += o
        log(f"    {c[0]:34s} {c[1]:13s} CSLS {g['plain + CSLS']:5.2f}  E2b {g[E2B]:5.2f}  plain {g['plain']:5.2f}  "
            f"E2b + CSLS {g[E2B + ' + CSLS']:5.2f}  {'ok' if o else 'no'}")
    h3 = ok >= 5
    log(f"    -> H3 {'PASS' if h3 else 'FAIL'} ({ok}/6)")
    return pts, {"H1": h1, "H2": h2, "H3": h3}


# ----------------------------------------------------------------------------- H4
def part_pseudo(S, cfg, seeds, out):
    from e3_predict import pseudo_pairs
    alpha_csv = Path(cfg["runs_dir"]) / "results" / "e3b" / "e3b_alpha.csv"
    alphas = pd.read_csv(alpha_csv).set_index(["config", "direction", "seed"])["alpha"] if alpha_csv.exists() else None
    if alphas is None:
        print(f"  NOTE: {alpha_csv} not found; P1m skipped")
    rows = []
    for name, enc, use_head in configs_of(cfg):
        t0 = time.time()
        for seed in seeds:
            iseed = seed if use_head else None
            dirs = {"image->audio": (enc["image"], iseed, enc["audio"], seed),
                    "audio->image": (enc["audio"], seed, enc["image"], iseed)}
            for direction, (qe, qs, pe, ps) in dirs.items():
                rules = [("P1", "P1", 1.0), ("P2", "P2", 1.0)]
                if alphas is not None:
                    rules.append(("P1m", "P1", float(alphas.loc[(name, direction, seed)])))
                for label, rule, a in rules:
                    q, p, pools = pseudo_pairs(S, qe, qs, pe, ps, rule, alpha=a)
                    rows.append({"config": name, "direction": direction, "seed": seed, "rule": label,
                                 **hubness_direction(q, p, pools, K, cfg["eval"]["ks"])})
        print(f"  pseudo | {name}: {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "e4_pseudo.csv", index=False)
    return df


def judge_pseudo(ps, hub, log):
    real = hub[hub.setting == "plain"].groupby(["config", "direction"])["skew"].mean()
    m = ps.groupby(["config", "direction", "rule"], sort=False)[["skew", "R@10"]].mean()["skew"].unstack("rule")
    log("\nH4  P2's hubness is closer to the real test's than P1's (and P1m's) on ≥ 5 of 6 curves")
    ok = {"P1": 0, "P1m": 0}
    for (name, direction), r in m.iterrows():
        t = real.loc[(name, direction)]
        line = f"    {name:34s} {direction:13s} real {t:5.2f}  P2 {r['P2']:5.2f}  P1 {r['P1']:5.2f}"
        for other in ok:
            if other in r:
                ok[other] += abs(r["P2"] - t) < abs(r[other] - t)
                line += f"  {other} {r[other]:5.2f}" if other == "P1m" else ""
        log(line)
    h4 = ok["P1"] >= 5 and ("P1m" not in m.columns or ok["P1m"] >= 5)
    log(f"    P2 closer than P1 on {ok['P1']}/6" + (f", than P1m on {ok['P1m']}/6" if "P1m" in m.columns else ""))
    log(f"    -> H4 {'PASS' if h4 else 'FAIL'}")
    return h4


# ----------------------------------------------------------------------------- H5
def part_resid(S, cfg, seeds, out):
    encs = []
    for _, enc, use_head in configs_of(cfg):
        for seed in seeds:
            encs += [(enc["image"], seed if use_head else None), (enc["audio"], seed)]
    rows = []
    for enc, seed in dict.fromkeys(encs):
        it, st = S.train_items(enc, seed), S.train(enc, seed)
        z_all = S.anchor_text(it["dataset"])[1]
        ok = np.flatnonzero(it["first"] >= 0)
        rng = np.random.default_rng(0)
        idx = rng.permutation(ok)[:RIDGE_MAX]
        x, z = it["x"][idx].astype(np.float64), z_all[it["first"][idx]].astype(np.float64)
        r = x - z - st["delta"]
        n = int(RIDGE_TRAIN * len(idx))
        res = {"encoder": enc, "seed": "native" if seed is None else seed, "items": len(idx)}
        for label, zz in (("R2", z), ("R2 shuffled", z[rng.permutation(len(z))])):
            mz, mr = zz[:n].mean(0), r[:n].mean(0)
            A, B = zz[:n] - mz, r[:n] - mr
            W = np.linalg.solve(A.T @ A + RIDGE * np.eye(A.shape[1]), A.T @ B)
            pred = (zz[n:] - mz) @ W + mr
            res[label] = float(1 - ((r[n:] - pred) ** 2).sum() / ((r[n:] - mr) ** 2).sum())
        rows.append(res)
        print(f"  resid | {enc} seed {res['seed']}: R² {res['R2']:.3f} (shuffled {res['R2 shuffled']:.3f})", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "e4_resid.csv", index=False)
    return df


def judge_resid(df, log):
    g = df.groupby("encoder", sort=False)[["R2", "R2 shuffled"]].mean()
    log("\nH5  captions predict residuals: held-out R² ≥ 0.10, shuffled control < 0.02 (every encoder)")
    for enc, r in g.iterrows():
        log(f"    {enc:12s} R² {r['R2']:.3f}   shuffled {r['R2 shuffled']:.3f}")
    h5 = bool((g["R2"] >= 0.10).all() and (g["R2 shuffled"] < 0.02).all())
    log(f"    -> H5 {'PASS' if h5 else 'FAIL'}")
    return h5


def figures(pts, hub, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    colors = {"query": "#0a5cff", "candidate": "#7a7f8a", "both": "#e6261f"}
    for ax, xcol, xl in ((axes[0], "dskew", "Δ skew of N10 (hubness) vs plain"), (axes[1], "dgap", "Δ query gap vs plain")):
        for mode, c in colors.items():
            d = pts[(pts.dial == "mean") & (pts["mode"] == mode)]
            ax.scatter(d[xcol], d.dR, s=14, color=c, alpha=.7, label=f"mean dial, {mode}")
        d = pts[pts.dial != "mean"]
        ax.scatter(d[xcol], d.dR, s=40, marker="*", color="#111", label="E2b dials")
        ax.axhline(0, color="#999", lw=.8)
        ax.axvline(0, color="#999", lw=.8)
        ax.set_xlabel(xl)
        ax.set_ylabel("Δ R@10 (points)")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figs" / "e4_hubness_vs_recall.png", dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--parts", nargs="*", default=["hub", "pseudo", "resid"], choices=["hub", "pseudo", "resid"])
    p.add_argument("--seeds", nargs="*", type=int)
    args = p.parse_args()
    cfg = load_config(args.config)
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    out = Path(cfg["runs_dir"]) / "results" / "e4"
    (out / "figs").mkdir(parents=True, exist_ok=True)
    S, lines, verdict = Store(cfg), [], {}

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    hub = None
    if "hub" in args.parts:
        hub = part_hub(S, cfg, seeds, out)
    elif (out / "e4_hub.csv").exists():
        hub = pd.read_csv(out / "e4_hub.csv")
    ps = part_pseudo(S, cfg, seeds, out) if "pseudo" in args.parts else None
    rs = part_resid(S, cfg, seeds, out) if "resid" in args.parts else None

    log("\n================ E4 verdicts (pre-registered) ================")
    if hub is not None:
        pts, v = judge_hub(hub, log)
        verdict.update(v)
        figures(pts, hub, out)
    if ps is not None and hub is not None:
        verdict["H4"] = judge_pseudo(ps, hub, log)
    if rs is not None:
        verdict["H5"] = judge_resid(rs, log)
    log("\nSummary: " + "  ".join(f"{h} {'PASS' if v else 'FAIL'}" for h, v in sorted(verdict.items())))
    (out / "e4_verdicts.txt").write_text("\n".join(lines) + "\n")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
