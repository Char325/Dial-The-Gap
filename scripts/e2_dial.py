"""E2: the gap dial. Which side of the correction changes rankings, and how much is helpful?

E1 only tried lambda = 0 and 1, correcting both sides at once. E2 sweeps the correction strength
lambda (configs/default.yaml sweep.lambdas, 0 to 1.5) and corrects one side at a time:

  query      only the query is shifted:      q_lambda = N(q - lambda * Delta_query)
  candidate  only the candidates are shifted: c_lambda = N(c - lambda * Delta_candidate)
  both       both are shifted (E1's lambda = 1 is this mode at 1.0)

for both directions (image->audio and audio->image), every encoder pair and seed, with and without
CSLS hubness correction. Deltas come from TRAINING pairs only (as in E1). For CSLS, the training query
bank gets the same shift as the queries.

The prediction from the proposal: before renormalization, shifting the candidates adds the same
amount to every candidate's score for a given query, so candidate-only correction should barely move
recall (only through renormalization); query-only correction carries the effect.

Configurations: each encoder pair with its trained image head, plus "native image" for a pair whose
image encoder is the anchor (CLIP B/32): CLIP's own image vectors, whose gap is larger (0.83 vs 0.69).

Output, under $DTG_DATA/runs/results/e2/<split>/:
  e2_runs.csv      one row per (config, seed, direction, mode, lambda, csls)
  e2_summary.csv   mean and std over seeds
  figs/<config>_<direction>.png   recall@1 and @10 against lambda, one line per mode
At lambda = 0 every mode equals E1's plain (and plain + CSLS) result on the same split: printed as a check.

Usage:  python scripts/e2_dial.py [--split dev|test|all] [--no-csls]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtg.bridge import CSLS_K, Store                                     # noqa: E402
from dtg.config import load_config                                       # noqa: E402
from dtg.geometry import shift                                           # noqa: E402
from dtg.leakage import load_split                                       # noqa: E402
from dtg.retrieval import bias_spread, csls_penalty, evaluate_direction, make_pools  # noqa: E402

MODES = ("query", "candidate", "both")
COLORS = {"query": "#0a5cff", "candidate": "#7a7f8a", "both": "#e6261f"}


def plot(df, cfg_name, direction, ks, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[(df.config == cfg_name) & (df.direction == direction)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, k in zip(axes, (ks[0], ks[-1])):
        for mode in MODES:
            for csls, style in ((False, "-"), (True, "--")):
                g = d[(d["mode"] == mode) & (d.csls == csls)].groupby("lambda")[f"R@{k}"]
                if not len(g):
                    continue
                m, s = g.mean(), g.std(ddof=0).fillna(0)
                ax.plot(m.index, m.values, style, color=COLORS[mode], lw=2,
                        label=f"{mode}{' + CSLS' if csls else ''}")
                ax.fill_between(m.index, m - s, m + s, color=COLORS[mode], alpha=.12, lw=0)
        ax.axvline(1.0, color="#bbb", lw=1, zorder=0)
        ax.set_xlabel("λ (correction strength)")
        ax.set_ylabel(f"R@{k} (%)")
        ax.set_title(f"{direction}, R@{k}")
        ax.grid(alpha=.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle(cfg_name, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    p.add_argument("--seeds", nargs="*", type=int)
    p.add_argument("--pairs", nargs="*", help="encoder pair names from the config (default: all)")
    p.add_argument("--no-csls", action="store_true", help="skip the CSLS runs (about half the time)")
    p.add_argument("--no-native", action="store_true", help="skip the native-image configuration")
    args = p.parse_args()

    cfg = load_config(args.config)
    ev, sw = cfg["eval"], cfg["sweep"]
    ks = ev["ks"]
    lambdas = sorted(set([0.0] + [float(x) for x in sw["lambdas"]]))
    modes = [m for m in sw.get("modes", MODES) if m in MODES]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    pairs = {k: v for k, v in cfg["encoder_pairs"].items() if not args.pairs or k in args.pairs}
    out = Path(cfg["runs_dir"]) / "results" / "e2" / args.split
    (out / "figs").mkdir(parents=True, exist_ok=True)

    ids = load_split(cfg, args.split, ev.get("leakage_threshold", 0.95))
    pools = make_pools(ids, ev["pool_size"], ev["n_pools"])
    print(f"split '{args.split}': {len(ids)} clips, {len(pools)} pools of {len(pools[0])} | "
          f"λ = {lambdas[0]}..{lambdas[-1]} ({len(lambdas)} values) | modes {modes} | CSLS {'off' if args.no_csls else 'on'}")

    configs = []                                   # (name, pair, image encoder, use the image head?)
    for pair, enc in pairs.items():
        configs.append((pair, pair, enc, True))
        if enc["image"] == cfg["anchor"] and not args.no_native:
            configs.append((f"{pair} (native image)", pair, enc, False))

    S, rows, diag = Store(cfg), [], []
    for name, pair, enc, use_head in configs:
        t0 = time.time()
        for seed in seeds:
            iseed = seed if use_head else None
            A, B = S.train(enc["image"], iseed), S.train(enc["audio"], seed)
            X, Y = S.test(enc["image"], iseed, ids), S.test(enc["audio"], seed, ids)
            # direction: (query vectors, query Delta, query training bank), (candidates, candidate Delta)
            directions = {"image->audio": ((X, A["delta"], A["bank"]), (Y, B["delta"])),
                          "audio->image": ((Y, B["delta"], B["bank"]), (X, A["delta"]))}
            for direction, ((Q, dQ, bank), (C, dC)) in directions.items():
                diag.append({"config": name, "seed": seed, "direction": direction,
                             "query gap": float(np.linalg.norm(dQ)), "candidate gap": float(np.linalg.norm(dC)),
                             "bias spread": bias_spread(dQ, C, pools)})
                cache = {}
                for mode in modes:
                    for lam in lambdas:
                        lq = lam if mode in ("query", "both") else 0.0
                        lc = lam if mode in ("candidate", "both") else 0.0
                        base = {"config": name, "pair": pair, "native_image": not use_head, "seed": seed,
                                "direction": direction, "mode": mode, "lambda": lam}
                        if (lq, lc) not in cache:          # lambda = 0 is the same in every mode
                            Qs, Cs = shift(Q, lq, dQ), shift(C, lc, dC)
                            res = [(False, evaluate_direction(Qs, Cs, pools, ks))]
                            if not args.no_csls:
                                pen = csls_penalty(Cs, shift(bank, lq, dQ), CSLS_K)
                                res.append((True, evaluate_direction(Qs, Cs, pools, ks, pen)))
                            cache[(lq, lc)] = res
                        for csls, r in cache[(lq, lc)]:
                            rows.append({**base, "csls": csls, **r})
        print(f"  {name}: done in {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "e2_runs.csv", index=False)
    metrics = [f"R@{k}" for k in ks] + ["median margin", "score spread"]
    summ = df.groupby(["config", "direction", "mode", "csls", "lambda"], sort=False)[metrics].agg(["mean", "std"])
    summ.columns = [f"{m} {s}" for m, s in summ.columns]
    summ.reset_index().to_csv(out / "e2_summary.csv", index=False)
    pd.DataFrame(diag).to_csv(out / "e2_diagnostics.csv", index=False)

    for name, *_ in configs:
        for direction in ("image->audio", "audio->image"):
            slug = name.replace(" ", "_").replace("(", "").replace(")", "")
            plot(df, name, direction, ks, out / "figs" / f"{slug}_{direction.replace('->', '_to_')}.png")

    # ---- printed summary: for each curve, the start, the best lambda, and lambda = 1
    k1, kn = ks[0], ks[-1]
    print(f"\nChange in recall vs λ = 0 (percentage points), mean over {len(seeds)} seeds. "
          f"'best' = λ with the highest mean R@{k1}.")
    for csls in ([False] if args.no_csls else [False, True]):
        print(f"\n=== {'with CSLS' if csls else 'without CSLS'} ===")
        print(f"  {'config':34s} {'direction':13s} {'mode':10s} {'R@'+str(k1)+' at 0':>9s} "
              f"{'best λ':>7s} {'Δ@best':>7s} {'Δ@λ=1':>7s} | {'R@'+str(kn)+' at 0':>10s} {'Δ@λ=1':>7s}")
        for (name, direction, mode), g in df[df.csls == csls].groupby(["config", "direction", "mode"], sort=False):
            m = g.groupby("lambda")[[f"R@{k1}", f"R@{kn}"]].mean()
            r0, best = m.loc[0.0], m[f"R@{k1}"].idxmax()
            at1 = m.loc[1.0] if 1.0 in m.index else m.iloc[(np.abs(m.index - 1.0)).argmin()]
            print(f"  {name:34s} {direction:13s} {mode:10s} {r0[f'R@{k1}']:9.2f} {best:7.1f} "
                  f"{m.loc[best, f'R@{k1}'] - r0[f'R@{k1}']:+7.2f} {at1[f'R@{k1}'] - r0[f'R@{k1}']:+7.2f} | "
                  f"{r0[f'R@{kn}']:10.2f} {at1[f'R@{kn}'] - r0[f'R@{kn}']:+7.2f}")

    print("\nDiagnostics (mean over seeds): the gap of each side, and how much a query-side shift moves scores")
    for (name, direction), g in pd.DataFrame(diag).groupby(["config", "direction"], sort=False):
        sp = df[(df.config == name) & (df.direction == direction) & (df["lambda"] == 0) & (~df.csls)]["score spread"].mean()
        print(f"  {name:34s} {direction:13s} query ||Δ|| {g['query gap'].mean():.3f}  candidate ||Δ|| "
              f"{g['candidate gap'].mean():.3f}  bias spread {g['bias spread'].mean():.4f} vs score spread {sp:.4f}")
    print(f"\nCheck: λ = 0 rows should match E1 'plain' (and 'plain + CSLS') on split '{args.split}'.")
    print(f"Saved to {out} (figures in {out / 'figs'})")


if __name__ == "__main__":
    main()
