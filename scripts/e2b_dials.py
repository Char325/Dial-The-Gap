"""E2b: dials that change the shape of the clouds, not just their position. Tuned on dev, tested once.

Implements docs/E2B_PREREGISTRATION.md. Dials (src/dtg/dials.py), each fitted on training data only:
  mean  E2's shift N(x - lam Delta)                          (reference)
  cov   CORAL: move mean AND covariance onto the captions'
  proj  remove the modality mean and its top-k directions     (k = 0 is C3 centering)
in modes query / candidate / both, lam in LAMBDAS.

Step 1  python scripts/e2b_dials.py --split dev
        Runs the full grid on dev (no CSLS) and writes selection.json: the settings chosen by the
        pre-registered rule. Nothing about test is read.
Step 2  python scripts/e2b_dials.py --split test
        Evaluates ONLY plain and the dev-selected settings (with and without CSLS) on test, once,
        and prints the pre-registered verdict.

Output: $DTG_DATA/runs/results/e2b/<split>/  (e2b_runs.csv, selection.json on dev, e2b_test_summary.csv on test)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtg import dials                                                     # noqa: E402
from dtg.bridge import CSLS_K, Store                                      # noqa: E402
from dtg.config import load_config                                        # noqa: E402
from dtg.leakage import load_split                                        # noqa: E402
from dtg.retrieval import csls_penalty, evaluate_direction, make_pools   # noqa: E402

MODES = ("query", "candidate", "both")
LAMBDAS = (0.2, 0.4, 0.6, 0.8, 1.0)
PROJ_KS = (0, 1, 3, 10, 30)
NEW = ("cov", "proj")
METRIC = "R@10"
SUCCESS_MIN_CURVES, SUCCESS_MIN_MEAN = 4, 0.5


def grid():
    """Every (dial, k, mode, lam) setting run on dev; 'plain' is lam = 0."""
    out = [("plain", None, "none", 0.0)]
    for mode in MODES:
        for lam in LAMBDAS:
            out.append(("mean", None, mode, lam))
            out.append(("cov", None, mode, lam))
            out += [("proj", k, mode, lam) for k in PROJ_KS]
    return out


def key(s):
    dial, k, mode, lam = s
    return f"{dial}{'' if k is None else f'-k{k}'}|{mode}|{lam:.1f}"


def run(S, configs, seeds, ids, pools, ks, settings, csls):
    rows = []
    for name, enc, use_head in configs:
        t0 = time.time()
        for seed in seeds:
            iseed = seed if use_head else None
            X, Y = S.test(enc["image"], iseed, ids), S.test(enc["audio"], seed, ids)
            PI, PA = S.dials(enc["image"], iseed), S.dials(enc["audio"], seed)
            bankI, bankA = S.train(enc["image"], iseed)["bank"], S.train(enc["audio"], seed)["bank"]
            dirs = {"image->audio": (X, PI, bankI, Y, PA), "audio->image": (Y, PA, bankA, X, PI)}
            for direction, (Q, PQ, bank, C, PC) in dirs.items():
                tq, tc = {}, {}
                for s in settings:
                    dial, k, mode, lam = s
                    lq = lam if mode in ("query", "both") else 0.0
                    lc = lam if mode in ("candidate", "both") else 0.0
                    if (dial, k, lq) not in tq:
                        tq[(dial, k, lq)] = dials.apply(Q, PQ, dial, lq, k)
                    if (dial, k, lc) not in tc:
                        tc[(dial, k, lc)] = dials.apply(C, PC, dial, lc, k)
                    Qs, Cs = tq[(dial, k, lq)], tc[(dial, k, lc)]
                    for use_csls in ([False, True] if csls else [False]):
                        pen = csls_penalty(Cs, dials.apply(bank, PQ, dial, lq, k), CSLS_K) if use_csls else None
                        r = evaluate_direction(Qs, Cs, pools, ks, pen)
                        rows.append({"config": name, "seed": seed, "direction": direction, "setting": key(s),
                                     "dial": dial, "k": k, "mode": mode, "lambda": lam, "csls": use_csls,
                                     **{f"R@{kk}": r[f"R@{kk}"] for kk in ks}})
        print(f"  {name}: done in {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def gains(df, csls=False):
    """Per curve and setting: mean over seeds of R@10(setting) - R@10(plain), paired by seed."""
    d = df[df.csls == csls]
    base = d[d.setting == key(("plain", None, "none", 0.0))].set_index(["config", "direction", "seed"])[METRIC]
    d = d.assign(gain=d[METRIC].values - base.loc[list(zip(d.config, d.direction, d.seed))].values)
    return d


def select(df):
    """The pre-registered selection rule, applied to dev results (no CSLS)."""
    g = gains(df).groupby(["setting", "dial", "config", "direction"], sort=False)["gain"].mean().reset_index()
    curve_mean = g.groupby(["setting", "dial"], sort=False)["gain"].mean().reset_index()
    sel = {}
    for label, fams in (("global_new", NEW), ("global_mean", ("mean",))):
        c = curve_mean[curve_mean.dial.isin(fams)].sort_values("gain", ascending=False).iloc[0]
        sel[label] = {"setting": c.setting, "dev mean gain": round(float(c.gain), 3)}
    sel["per_curve_new"] = {}
    for (name, direction), gg in g[g.dial.isin(NEW)].groupby(["config", "direction"], sort=False):
        b = gg.sort_values("gain", ascending=False).iloc[0]
        sel["per_curve_new"][f"{name}|{direction}"] = {"setting": b.setting, "dev gain": round(float(b.gain), 3)}
    return sel


def parse(k):
    dial, mode, lam = k.split("|")
    kk = int(dial.split("-k")[1]) if "-k" in dial else None
    return (dial.split("-k")[0], kk, mode, float(lam))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--split", required=True, choices=["dev", "test"])
    p.add_argument("--seeds", nargs="*", type=int)
    args = p.parse_args()

    cfg = load_config(args.config)
    ev = cfg["eval"]
    ks = ev["ks"]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    root = Path(cfg["runs_dir"]) / "results" / "e2b"
    out = root / args.split
    out.mkdir(parents=True, exist_ok=True)
    ids = load_split(cfg, args.split, ev.get("leakage_threshold", 0.95))
    pools = make_pools(ids, ev["pool_size"], ev["n_pools"])

    configs = []
    for pair, enc in cfg["encoder_pairs"].items():
        configs.append((pair, enc, True))
        if enc["image"] == cfg["anchor"]:
            configs.append((f"{pair} (native image)", enc, False))
    S = Store(cfg)

    if args.split == "dev":
        settings = grid()
        print(f"dev: {len(ids)} clips | {len(settings)} settings per curve | no CSLS")
        df = run(S, configs, seeds, ids, pools, ks, settings, csls=False)
        df.to_csv(out / "e2b_runs.csv", index=False)
        sel = select(df)
        (out / "selection.json").write_text(json.dumps(sel, indent=2))
        g = gains(df)
        g = g[g.dial != "plain"].groupby(["dial", "config", "direction"], sort=False)["gain"].max().unstack("dial")
        print(f"\nBest dev gain in {METRIC} (points) per dial family, any mode/λ/k:")
        print(g.to_string(float_format=lambda v: f"{v:+.2f}"))
        print("\nSelection (pre-registered rule) written to selection.json:")
        print(json.dumps(sel, indent=2))
        print("\nNext: commit selection.json and dev results, then run --split test once.")
        return

    sel_path = root / "dev" / "selection.json"
    if not sel_path.exists():
        raise SystemExit(f"Missing {sel_path}: run --split dev first. Test settings come only from dev.")
    sel = json.loads(sel_path.read_text())
    chosen = {sel["global_new"]["setting"], sel["global_mean"]["setting"],
              *[v["setting"] for v in sel["per_curve_new"].values()], key(("plain", None, "none", 0.0))}
    settings = [parse(k) for k in chosen]
    print(f"test: {len(ids)} clips | evaluating plain + {len(settings) - 1} dev-selected settings, with and without CSLS")
    df = run(S, configs, seeds, ids, pools, ks, settings, csls=True)
    df.to_csv(out / "e2b_runs.csv", index=False)

    rows = []
    for csls in (False, True):
        g = gains(df, csls)
        for (name, direction), gg in g.groupby(["config", "direction"], sort=False):
            plain = gg[gg.setting == key(("plain", None, "none", 0.0))][METRIC].mean()
            for label, s in (("global new", sel["global_new"]["setting"]), ("global mean", sel["global_mean"]["setting"]),
                             ("per-curve new", sel["per_curve_new"][f"{name}|{direction}"]["setting"])):
                x = gg[gg.setting == s]["gain"]
                rows.append({"csls": csls, "config": name, "direction": direction, "selection": label, "setting": s,
                             f"plain {METRIC}": plain, "gain mean": x.mean(), "gain std": x.std(ddof=1),
                             "helps": bool(x.mean() > 0 and x.mean() > 2 * x.std(ddof=1))})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "e2b_test_summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 40):
        for csls in (False, True):
            print(f"\n=== test, {'with' if csls else 'without'} CSLS: gain in {METRIC} over plain"
                  f"{' + CSLS' if csls else ''} (points, mean ± std over seeds) ===")
            t = summ[summ.csls == csls].drop(columns="csls").copy()
            t[f"plain {METRIC}"] = t[f"plain {METRIC}"].map(lambda v: f"{v:.2f}")
            t["gain std"] = t["gain std"].map(lambda v: f"{v:.2f}")
            print(t.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))

    prim = summ[(~summ.csls) & (summ.selection == "global new")]
    mean_dial = summ[(~summ.csls) & (summ.selection == "global mean")]
    n_help, avg = int(prim.helps.sum()), float(prim["gain mean"].mean())
    ok = n_help >= SUCCESS_MIN_CURVES and avg >= SUCCESS_MIN_MEAN
    print(f"\nPre-registered primary (global new dial '{sel['global_new']['setting']}', no CSLS): "
          f"helps on {n_help}/{len(prim)} curves (need ≥ {SUCCESS_MIN_CURVES}), mean gain {avg:+.2f} "
          f"(need ≥ +{SUCCESS_MIN_MEAN})  ->  {'SUCCESS' if ok else 'NOT MET'}")
    print(f"Secondary: beats the dev-selected mean dial ('{sel['global_mean']['setting']}', mean gain "
          f"{mean_dial['gain mean'].mean():+.2f}): {avg > mean_dial['gain mean'].mean()}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
