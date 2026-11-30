"""E3b: P1 with difficulty matched to P2 (P1m), scored exactly like E3.

Implements docs/E3B_PREREGISTRATION.md. Commit that file before running this.
P1m: p_i = N(z_i + Delta_P + alpha * r_j), with alpha per (config, direction, seed) found by bisection so
that R@10 at lambda = 0 on the P1m pairs equals R@10 at lambda = 0 on the P2 pairs (training data only).
P1 and P2 are recomputed with E3's code for reference; they should match E3 exactly.

Output, under $DTG_DATA/runs/results/e3b/:
  e3b_alpha.csv        alpha, target and achieved lambda = 0 R@10 per config, direction, seed
  e3b_predictions.csv  predicted Delta R for P1m, P1, P2, B0, B1
  e3b_scores.csv       the four E3 scores per rule and metric
  figs/e3b_curves.png  observed curves with P1, P1m and P2 predictions

Usage:  python scripts/e3b_predict.py
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dtg.bridge import Store                                              # noqa: E402
from dtg.config import load_config                                        # noqa: E402
from dtg.retrieval import evaluate_direction                              # noqa: E402
from e3_predict import MODES, deltas, pseudo_pairs, score, sweep          # noqa: E402

ALPHA_RANGE, BISECT_STEPS = (0.0, 8.0), 20
E3_P1_SPEARMAN = 0.335      # E3's P1 Spearman on Delta R@10 (test), fixed in the pre-registration


def r_at_0(q, p, pools, k):
    return evaluate_direction(q, p, pools, [k])[f"R@{k}"]


def calibrate(S, qe, qs, pe, ps, target, k):
    """Bisection on alpha so that R@k(lambda = 0) of the P1m pairs matches target. Recall falls as alpha grows."""
    lo, hi = ALPHA_RANGE
    best = None
    for _ in range(BISECT_STEPS):
        mid = (lo + hi) / 2
        q, p, pools = pseudo_pairs(S, qe, qs, pe, ps, "P1", alpha=mid)
        r = r_at_0(q, p, pools, k)
        if best is None or abs(r - target) < abs(best[1] - target):
            best = (mid, r)
        if r > target:
            lo = mid          # too easy: more noise
        else:
            hi = mid
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--observed-split", default="test", choices=["test", "dev"])
    ap.add_argument("--seeds", nargs="*", type=int)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ks = cfg["eval"]["ks"]
    k1, kn = ks[0], ks[-1]
    lambdas = sorted(set([0.0] + [float(x) for x in cfg["sweep"]["lambdas"]]))
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    out = Path(cfg["runs_dir"]) / "results" / "e3b"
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

    S, rows, gaps, alphas = Store(cfg), [], [], []
    for name, enc, use_head in configs:
        t0 = time.time()
        for seed in seeds:
            iseed = seed if use_head else None
            A, B = S.train(enc["image"], iseed), S.train(enc["audio"], seed)
            dirs = {"image->audio": (enc["image"], iseed, A, enc["audio"], seed, B),
                    "audio->image": (enc["audio"], seed, B, enc["image"], iseed, A)}
            for direction, (qe, qs, Qst, pe, ps, Pst) in dirs.items():
                gaps.append({"config": name, "direction": direction, "seed": seed, "query gap": Qst["gap"]})
                q2, p2, pools = pseudo_pairs(S, qe, qs, pe, ps, "P2")
                target = r_at_0(q2, p2, pools, kn)
                alpha, got = calibrate(S, qe, qs, pe, ps, target, kn)
                alphas.append({"config": name, "direction": direction, "seed": seed, "alpha": alpha,
                               f"target R@{kn} (P2, λ=0)": target, f"achieved R@{kn} (P1m, λ=0)": got})
                for rule, (q, p) in (("P1", pseudo_pairs(S, qe, qs, pe, ps, "P1")[:2]), ("P2", (q2, p2)),
                                     ("P1m", pseudo_pairs(S, qe, qs, pe, ps, "P1", alpha=alpha)[:2])):
                    for r in sweep(q, p, Qst["delta"], Pst["delta"], pools, ks, lambdas):
                        rows.append({"rule": rule, "config": name, "direction": direction, "seed": seed, **r})
        print(f"  {name}: done in {time.time() - t0:.0f}s", flush=True)

    alphas = pd.DataFrame(alphas)
    alphas.to_csv(out / "e3b_alpha.csv", index=False)
    hit_edge = alphas["alpha"].ge(ALPHA_RANGE[1] - 1e-3)
    if hit_edge.any():
        print(f"NOTE: alpha reached the top of its range for {int(hit_edge.sum())} case(s); closest value used.")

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
    pred.to_csv(out / "e3b_predictions.csv", index=False)

    e2 = pd.read_csv(e2_csv)
    e2 = deltas(e2[~e2.csls.astype(bool)], keys, ks)
    obs = e2.groupby(keys + ["lambda"], sort=False)[[f"dR@{k}" for k in ks]].agg(["mean", "std"])
    obs.columns = [f"{m} {s}" for m, s in obs.columns]
    obs = obs.reset_index()

    scores = []
    for metric in (f"dR@{kn}", f"dR@{k1}"):
        for rule in ("P1m", "P1", "P2", "B0", "B1"):
            scores.append({"metric": metric.replace("dR", "ΔR"), "rule": rule, **score(pred[pred.rule == rule], obs, metric)})
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "e3b_scores.csv", index=False)

    print("\nCalibration (training data only): α per config and direction, mean over seeds")
    summ = alphas.groupby(["config", "direction"], sort=False).mean(numeric_only=True).drop(columns="seed")
    with pd.option_context("display.width", 200):
        print(summ.to_string(float_format=lambda v: f"{v:.2f}"))

    print(f"\nE3b scores against E2 '{args.observed_split}' (no CSLS). Primary: ΔR@{kn}.")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    prim = scores[scores.metric == f"ΔR@{kn}"].set_index("rule")
    m, b1 = prim.loc["P1m"], prim.loc["B1"]
    ok_sign = m["sign accuracy"] > m["majority-sign accuracy (B0)"] and m["sign accuracy"] > b1["sign accuracy"]
    ok_rho = m["spearman"] >= 0.5 and m["spearman"] > b1["spearman"]
    ok_p1 = m["spearman"] > E3_P1_SPEARMAN
    print(f"\nPre-registered (E3b): sign beats B0 and B1: {ok_sign} | Spearman >= 0.5 and beats B1: {ok_rho} | "
          f"Spearman beats E3's P1 ({E3_P1_SPEARMAN}): {ok_p1}  ->  "
          f"{'H SUPPORTED' if ok_sign and ok_rho and ok_p1 else 'H NOT SUPPORTED'}")
    print("Reminder: E3b is scored on the same, already-seen E2 test curves; it is weaker evidence than E3.")

    figures(pred, obs, out, kn)
    print(f"\nSaved to {out}")


def figures(pred, obs, out, kn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metric = f"dR@{kn}"
    curves = obs[["config", "direction"]].drop_duplicates().values.tolist()
    fig, axes = plt.subplots(len(curves), 3, figsize=(13, 2.6 * len(curves)), squeeze=False, sharex=True)
    styles = {"P1": ("#9aa0a6", ":"), "P1m": ("#0a5cff", "--"), "P2": ("#e6261f", "--")}
    for row, (name, direction) in enumerate(curves):
        for col, mode in enumerate(MODES):
            ax = axes[row, col]
            o = obs[(obs.config == name) & (obs.direction == direction) & (obs["mode"] == mode)]
            ax.plot(o["lambda"], o[f"{metric} mean"], "-", color="#111", lw=2, label="observed (E2 test)")
            for rule, (c, ls) in styles.items():
                pr = pred[(pred.rule == rule) & (pred.config == name) & (pred.direction == direction) & (pred["mode"] == mode)]
                ax.plot(pr["lambda"], pr[metric], ls, color=c, lw=1.5, label=rule)
            ax.axhline(0, color="#999", lw=.8)
            ax.set_title(f"{name}, {direction}, {mode}", fontsize=8)
            ax.grid(alpha=.25)
            if col == 0:
                ax.set_ylabel(f"ΔR@{kn}")
    for ax in axes[-1]:
        ax.set_xlabel("λ")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "figs" / "e3b_curves.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
