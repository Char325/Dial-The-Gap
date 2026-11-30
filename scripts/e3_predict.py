"""E3: predict E2's gap-dial curves from caption data alone, then score the prediction.

Implements docs/E3_PREREGISTRATION.md exactly. Do not change a rule, a threshold or a metric here
without recording it as a deviation from that file.

Prediction rules (training data only: projected COCO train images, AudioCaps train audio, their
anchor captions, and statistics of these; never a VGGSound vector, never an E2 result):
  P1 (primary)   each training query's unseen partner is simulated from its own first caption:
                 p_i = N(z_i + Delta_P + r_j), r_j = (x_j - z_j) - Delta_P from a random training pair j
                 of the partner modality P
  P2 (secondary) each query's partner is the real training item of modality P whose first caption is
                 most similar (cosine) to the query's first caption
  B0             no change: predicted Delta R = 0 everywhere
  B1             gap size: predicted Delta R = -lambda * ||Delta_query|| for query and both modes, 0 for candidate
For P1 and P2: 5 pools of 1,000 training queries (fixed seed 0), then exactly E2's sweep (modes, lambda
grid, shift N(x - lambda * Delta), recall code), without CSLS, averaged over the seeds.

Scoring against E2's TEST split (no CSLS), primary metric R@10, secondary R@1:
  1 sign accuracy over points whose observed |Delta R| > 2 x its seed std (sample std, ddof=1),
    against B0 (majority sign) and B1
  2 Spearman correlation over all 270 points (lambda > 0), against B1
  3 best lambda per curve: hit if within 0.2 of the observed best (lambda = 0 included)
  4 mode ordering of |Delta R@10| at lambda = 1 across query / candidate / both
Success (pre-registered): P1 sign accuracy > B0 and > B1, and Spearman >= 0.5 and > B1's.

Output, under $DTG_DATA/runs/results/e3/:
  e3_predictions.csv  predicted Delta R per rule, config, direction, mode, lambda
  e3_observed.csv     observed Delta R (mean, std over seeds) from E2
  e3_scores.csv       the four scores per rule and metric
  figs/e3_scatter.png predicted vs observed Delta R@10;  figs/e3_curves.png  observed vs P1/P2 curves

Usage:  python scripts/e3_predict.py            (requires E2 on the test split)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtg.bridge import Store                         # noqa: E402
from dtg.config import load_config                   # noqa: E402
from dtg.geometry import shift                       # noqa: E402
from dtg.heads import l2n                            # noqa: E402
from dtg.retrieval import evaluate_direction         # noqa: E402

MODES = ("query", "candidate", "both")
N_POOLS, POOL, SEED = 5, 1000, 0
BEST_LAMBDA_TOL = 0.2


# ----------------------------------------------------------------------------- pseudo-pairs
def pseudo_pairs(S, q_enc, q_seed, p_enc, p_seed, rule, alpha=1.0):
    """Training queries of one modality and simulated (P1) or caption-matched (P2) partners.
    alpha scales P1's residual (E3b's P1m); alpha = 1 is E3's P1 exactly."""
    Qi, Pi, Pst = S.train_items(q_enc, q_seed), S.train_items(p_enc, p_seed), S.train(p_enc, p_seed)
    zQ, zP = S.anchor_text(Qi["dataset"])[1], S.anchor_text(Pi["dataset"])[1]
    rng = np.random.default_rng(SEED)
    q_pool = np.flatnonzero(Qi["first"] >= 0)
    items = rng.choice(q_pool, size=N_POOLS * POOL, replace=False)
    q = Qi["x"][items]
    zq = zQ[Qi["first"][items]]
    p_pool = np.flatnonzero(Pi["first"] >= 0)
    if rule == "P1":
        js = rng.choice(p_pool, size=len(items), replace=True)
        r = (Pi["x"][js] - zP[Pi["first"][js]]) - Pst["delta"]
        p = l2n(zq + Pst["delta"] + (r if alpha == 1.0 else alpha * r))
    else:                                                     # P2: nearest caption in the partner modality
        zp_first = zP[Pi["first"][p_pool]]
        best = np.empty(len(items), dtype=int)
        for s in range(0, len(items), 1024):
            best[s:s + 1024] = (zq[s:s + 1024] @ zp_first.T).argmax(1)
        p = Pi["x"][p_pool[best]]
    pools = [np.arange(i * POOL, (i + 1) * POOL) for i in range(N_POOLS)]
    return q, p, pools


def sweep(Q, C, dQ, dC, pools, ks, lambdas):
    """E2's sweep without CSLS: recall for every mode and lambda."""
    out, cache = [], {}
    for mode in MODES:
        for lam in lambdas:
            lq = lam if mode in ("query", "both") else 0.0
            lc = lam if mode in ("candidate", "both") else 0.0
            if (lq, lc) not in cache:
                cache[(lq, lc)] = evaluate_direction(shift(Q, lq, dQ), shift(C, lc, dC), pools, ks)
            out.append({"mode": mode, "lambda": lam, **{f"R@{k}": cache[(lq, lc)][f"R@{k}"] for k in ks}})
    return out


def deltas(df, keys, ks):
    """Per-seed Delta R = R(lambda) - R(0) within each curve."""
    df = df.copy()
    base = df[df["lambda"] == 0].set_index(keys + ["seed"])
    for k in ks:
        df[f"dR@{k}"] = df[f"R@{k}"] - df.set_index(keys + ["seed"]).index.map(base[f"R@{k}"]).values
    return df


# ----------------------------------------------------------------------------- scoring
def score(pred, obs, metric):
    """The four pre-registered scores for one rule's predictions on one metric (e.g. 'dR@10')."""
    from scipy.stats import spearmanr
    keys = ["config", "direction", "mode", "lambda"]
    m = obs.merge(pred[keys + [metric]].rename(columns={metric: "pred"}), on=keys)
    pts = m[m["lambda"] > 0]
    sig = pts[pts[f"{metric} mean"].abs() > 2 * pts[f"{metric} std"]]
    obs_sign = np.sign(sig[f"{metric} mean"])
    out = {"points": len(pts), "significant points": len(sig)}
    out["sign accuracy"] = float((np.sign(sig["pred"]) == obs_sign).mean()) if len(sig) else np.nan
    out["majority-sign accuracy (B0)"] = float(max((obs_sign > 0).mean(), (obs_sign < 0).mean())) if len(sig) else np.nan
    out["spearman"] = float(spearmanr(pts["pred"], pts[f"{metric} mean"])[0]) if pts["pred"].std() > 0 else np.nan

    hits, curves = 0, 0
    for _, g in m.groupby(["config", "direction", "mode"]):
        pb = g.loc[g["pred"].idxmax(), "lambda"] if g["pred"].std() > 0 else np.nan
        ob = g.loc[g[f"{metric} mean"].idxmax(), "lambda"]
        curves += 1
        hits += int(not np.isnan(pb) and abs(pb - ob) <= BEST_LAMBDA_TOL + 1e-9)
    out["best-lambda hits"] = f"{hits}/{curves}"

    # A (config, direction) whose predicted |Delta R| has tied modes gives no ordering: skipped and counted.
    agree, total, tied = 0, 0, 0
    at1 = m[np.isclose(m["lambda"], 1.0)]
    for _, g in at1.groupby(["config", "direction"]):
        g = g.set_index("mode").loc[list(MODES)]
        pa, oa = g["pred"].abs().values, g[f"{metric} mean"].abs().values
        if len(set(np.round(pa, 9))) < 3:
            tied += 1
            continue
        total += 1
        agree += int(list(np.argsort(pa, kind="stable")) == list(np.argsort(oa, kind="stable")))
    out["mode-ordering matches"] = f"{agree}/{total}" + (f" ({tied} tied, skipped)" if tied else "")
    return out


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--observed-split", default="test", choices=["test", "dev"],
                   help="E2 split to score against; the pre-registration scores against test")
    p.add_argument("--seeds", nargs="*", type=int)
    args = p.parse_args()

    cfg = load_config(args.config)
    ks = cfg["eval"]["ks"]
    k1, kn = ks[0], ks[-1]
    lambdas = sorted(set([0.0] + [float(x) for x in cfg["sweep"]["lambdas"]]))
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    out = Path(cfg["runs_dir"]) / "results" / "e3"
    (out / "figs").mkdir(parents=True, exist_ok=True)

    e2_csv = Path(cfg["runs_dir"]) / "results" / "e2" / args.observed_split / "e2_runs.csv"
    if not e2_csv.exists():
        raise SystemExit(f"Missing {e2_csv}. Run E2 on the {args.observed_split} split first.")
    if args.observed_split != "test":
        print("NOTE: scoring against dev; the pre-registered evaluation is the test split.")

    configs = []
    for pair, enc in cfg["encoder_pairs"].items():
        configs.append((pair, enc, True))
        if enc["image"] == cfg["anchor"]:
            configs.append((f"{pair} (native image)", enc, False))

    # ---- predictions from training data only
    S, rows, gaps = Store(cfg), [], []
    for name, enc, use_head in configs:
        t0 = time.time()
        for seed in seeds:
            iseed = seed if use_head else None
            A, B = S.train(enc["image"], iseed), S.train(enc["audio"], seed)
            dirs = {"image->audio": (enc["image"], iseed, A, enc["audio"], seed, B),
                    "audio->image": (enc["audio"], seed, B, enc["image"], iseed, A)}
            for direction, (qe, qs, Qst, pe, ps, Pst) in dirs.items():
                gaps.append({"config": name, "direction": direction, "seed": seed, "query gap": Qst["gap"]})
                for rule in ("P1", "P2"):
                    q, pp, pools = pseudo_pairs(S, qe, qs, pe, ps, rule)
                    for r in sweep(q, pp, Qst["delta"], Pst["delta"], pools, ks, lambdas):
                        rows.append({"rule": rule, "config": name, "direction": direction, "seed": seed, **r})
        print(f"  {name}: predictions done in {time.time() - t0:.0f}s", flush=True)

    keys = ["config", "direction", "mode"]
    sim = deltas(pd.DataFrame(rows), ["rule"] + keys, ks)
    pred = sim.groupby(["rule"] + keys + ["lambda"], sort=False)[[f"R@{k}" for k in ks] + [f"dR@{k}" for k in ks]] \
              .mean().reset_index()
    qgap = pd.DataFrame(gaps).groupby(["config", "direction"])["query gap"].mean()
    b = pred[pred.rule == "P1"].copy()
    for rule, fn in (("B0", lambda r: 0.0),
                     ("B1", lambda r: 0.0 if r["mode"] == "candidate" else -r["lambda"] * qgap[(r["config"], r["direction"])])):
        bb = b[keys + ["lambda"]].copy()
        bb["rule"] = rule
        for k in ks:
            bb[f"dR@{k}"] = b.apply(fn, axis=1).values
        pred = pd.concat([pred, bb], ignore_index=True)
    pred.to_csv(out / "e3_predictions.csv", index=False)

    # ---- observed (E2, no CSLS)
    e2 = pd.read_csv(e2_csv)
    e2 = deltas(e2[~e2.csls.astype(bool)], keys, ks)
    obs = e2.groupby(keys + ["lambda"], sort=False)[[f"dR@{k}" for k in ks]].agg(["mean", "std"])
    obs.columns = [f"{m} {s}" for m, s in obs.columns]
    obs = obs.reset_index()
    obs.to_csv(out / "e3_observed.csv", index=False)

    # ---- scores
    scores = []
    for metric in (f"dR@{kn}", f"dR@{k1}"):
        for rule in ("P1", "P2", "B0", "B1"):
            scores.append({"metric": metric.replace("dR", "ΔR"), "rule": rule,
                           **score(pred[pred.rule == rule], obs, metric)})
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "e3_scores.csv", index=False)

    print(f"\nE3 scores against E2 '{args.observed_split}' (no CSLS). Primary: ΔR@{kn}.")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    prim = scores[scores.metric == f"ΔR@{kn}"].set_index("rule")
    p1, b1 = prim.loc["P1"], prim.loc["B1"]
    ok_sign = p1["sign accuracy"] > p1["majority-sign accuracy (B0)"] and p1["sign accuracy"] > b1["sign accuracy"]
    ok_rho = p1["spearman"] >= 0.5 and p1["spearman"] > b1["spearman"]
    print(f"\nPre-registered success: sign accuracy beats B0 and B1: {ok_sign} | "
          f"Spearman >= 0.5 and beats B1: {ok_rho}  ->  {'SUCCESS' if ok_sign and ok_rho else 'NOT MET'}")

    # ---- qualitative predictions on the observed curves
    at1 = obs[np.isclose(obs["lambda"], 1.0)].set_index(keys)[f"dR@{kn} mean"]
    print(f"\nQualitative checks on observed ΔR@{kn} at λ = 1:")
    for (name, direction), _ in obs.groupby(["config", "direction"], sort=False):
        qv, cv, bv = (at1[(name, direction, m)] for m in MODES)
        print(f"  {name:34s} {direction:13s} |candidate| < |query|: {abs(cv) < abs(qv)!s:5s} "
              f"(query {qv:+.2f}, candidate {cv:+.2f}, both {bv:+.2f}; |both - query| {abs(bv - qv):.2f})")

    # ---- absolute levels (reported, not scored)
    lvl = pred[(pred.rule.isin(["P1", "P2"])) & (pred["lambda"] == 0) & (pred["mode"] == "query")]
    print(f"\nRecall at λ = 0 on pseudo-pairs (not scored; VGGSound levels are about 4-5% R@1, 22-25% R@10):")
    for _, r in lvl.iterrows():
        print(f"  {r.rule} {r.config:34s} {r.direction:13s} R@{k1} {r[f'R@{k1}']:5.1f}  R@{kn} {r[f'R@{kn}']:5.1f}")

    figures(pred, obs, out, kn)
    print(f"\nSaved to {out}")


def figures(pred, obs, out, kn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = ["config", "direction", "mode", "lambda"]
    metric = f"dR@{kn}"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, rule in zip(axes, ("P1", "P2", "B1")):
        m = obs.merge(pred[pred.rule == rule][keys + [metric]], on=keys)
        m = m[m["lambda"] > 0]
        for direction, c in (("image->audio", "#0a5cff"), ("audio->image", "#e6261f")):
            d = m[m.direction == direction]
            ax.scatter(d[metric], d[f"{metric} mean"], s=12, alpha=.6, color=c, label=direction)
        ax.axhline(0, color="#999", lw=.8)
        ax.axvline(0, color="#999", lw=.8)
        ax.set_title(rule)
        ax.set_xlabel(f"predicted ΔR@{kn}")
        ax.set_ylabel(f"observed ΔR@{kn} (test)")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figs" / "e3_scatter.png", dpi=130)
    plt.close(fig)

    curves = obs[["config", "direction"]].drop_duplicates().values.tolist()
    fig, axes = plt.subplots(len(curves) // 2 + len(curves) % 2, 2, figsize=(12, 3.2 * ((len(curves) + 1) // 2)),
                             squeeze=False)
    colors = {"query": "#0a5cff", "candidate": "#7a7f8a", "both": "#e6261f"}
    for ax, (name, direction) in zip(axes.flat, curves):
        for mode in MODES:
            o = obs[(obs.config == name) & (obs.direction == direction) & (obs["mode"] == mode)]
            ax.plot(o["lambda"], o[f"{metric} mean"], "-", color=colors[mode], lw=2, label=f"{mode} observed")
            for rule, style in (("P1", "--"), ("P2", ":")):
                pr = pred[(pred.rule == rule) & (pred.config == name) & (pred.direction == direction) & (pred["mode"] == mode)]
                ax.plot(pr["lambda"], pr[metric], style, color=colors[mode], lw=1.4,
                        label=f"{mode} {rule}" if name == curves[0][0] and direction == curves[0][1] else None)
        ax.axhline(0, color="#999", lw=.8)
        ax.set_title(f"{name}, {direction}", fontsize=10)
        ax.set_xlabel("λ")
        ax.set_ylabel(f"ΔR@{kn}")
        ax.grid(alpha=.25)
    for ax in list(axes.flat)[len(curves):]:
        ax.axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "figs" / "e3_curves.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
