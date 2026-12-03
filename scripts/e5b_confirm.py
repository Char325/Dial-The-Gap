"""E5b: re-test the main claims of E2-E4 on the fresh E5 holdout (3,000 VGGSound train clips that no
experiment has evaluated on). Predictions and thresholds are fixed in docs/E5_PREREGISTRATION.md.

  C1  shifting candidates moves R@10 less than shifting queries (λ = 1)                  [E2]
  C2  the mean dial does not help                                                        [E2]
  C3  E2b's projection dial gives a positive average gain                                [E2b]
  C4  CSLS helps on every curve                                                          [E1/E2]
  C5  the projection dial adds nothing on top of CSLS                                    [E2b]
  C6  change in hubness predicts change in R@10, better than change in gap               [E4 H2]
  C7  E3's training-only forecasts: P2 Spearman ≥ 0.5 and above P1's                     [E3]

Output: $DTG_DATA/runs/results/e5b/  (e5b_runs.csv, e5b_verdicts.txt)
Usage:  python scripts/e5b_confirm.py        (needs E3's e3_predictions.csv for C7)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dtg import dials, fresh                                             # noqa: E402
from dtg.bridge import CSLS_K, Store                                     # noqa: E402
from dtg.config import load_config                                       # noqa: E402
from dtg.retrieval import csls_penalty, hubness_direction, make_pools   # noqa: E402
from e3_predict import score                                             # noqa: E402
from e4_mechanism import gap_items                                       # noqa: E402

MODES = ("query", "candidate", "both")
E2B = "proj-k30|query|0.4"
E4_LAMBDAS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4)


def settings(lambdas):
    s = [("plain", "mean", None, "none", 0.0, False)]
    s += [(f"mean|{m}|{l:.1f}", "mean", None, m, l, False) for m in MODES for l in lambdas if l > 0]
    s += [(E2B, "proj", 30, "query", 0.4, False), ("proj-k0|query|1.0", "proj", 0, "query", 1.0, False),
          ("cov|both|1.0", "cov", None, "both", 1.0, False),
          ("plain + CSLS", "mean", None, "none", 0.0, True), (E2B + " + CSLS", "proj", 30, "query", 0.4, True)]
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--seeds", nargs="*", type=int)
    args = p.parse_args()
    cfg = load_config(args.config)
    ev = cfg["eval"]
    ks = ev["ks"]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    lambdas = sorted({round(float(x), 1) for x in cfg["sweep"]["lambdas"]} | set(E4_LAMBDAS))
    out = Path(cfg["runs_dir"]) / "results" / "e5b"
    out.mkdir(parents=True, exist_ok=True)
    ids = fresh.load(cfg, "holdout")
    pools = make_pools(ids, ev["pool_size"], ev["n_pools"])
    print(f"fresh holdout: {len(ids)} clips")

    configs = []
    for pair, enc in cfg["encoder_pairs"].items():
        configs.append((pair, enc, True))
        if enc["image"] == cfg["anchor"]:
            configs.append((f"{pair} (native image)", enc, False))

    S, rows = Store(cfg), []
    for name, enc, use_head in configs:
        t0 = time.time()
        for seed in seeds:
            iseed = seed if use_head else None
            X, Y = S.test(enc["image"], iseed, ids, "fresh"), S.test(enc["audio"], seed, ids, "fresh")
            sides = {"image->audio": ((X, enc["image"], iseed), (Y, enc["audio"], seed)),
                     "audio->image": ((Y, enc["audio"], seed), (X, enc["image"], iseed))}
            for direction, ((Q, qe, qs), (C, ce, cs)) in sides.items():
                PQ, PC, bank = S.dials(qe, qs), S.dials(ce, cs), S.train(qe, qs)["bank"]
                gx, gz = gap_items(S, qe, qs)
                for label, dial, k, mode, lam, csls in settings(lambdas):
                    lq = lam if mode in ("query", "both") else 0.0
                    lc = lam if mode in ("candidate", "both") else 0.0
                    Qs, Cs = dials.apply(Q, PQ, dial, lq, k), dials.apply(C, PC, dial, lc, k)
                    pen = csls_penalty(Cs, dials.apply(bank, PQ, dial, lq, k), CSLS_K) if csls else None
                    r = hubness_direction(Qs, Cs, pools, 10, ks, pen)
                    gap = float(np.linalg.norm((dials.apply(gx, PQ, dial, lq, k) - gz).mean(0)))
                    rows.append({"config": name, "direction": direction, "seed": seed, "setting": label, "dial": dial,
                                 "mode": mode, "lambda": lam, "csls": csls, "query gap": gap, **r})
        print(f"  {name}: {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "e5b_runs.csv", index=False)

    # per-seed change from plain (same curve, same seed)
    base = df[df.setting == "plain"].set_index(["config", "direction", "seed"])
    key = list(zip(df.config, df.direction, df.seed))
    for c, b in (("dR", "R@10"), ("dR1", "R@1"), ("dskew", "skew"), ("dgap", "query gap")):
        df[c] = df[b].values - base.loc[key, b].values
    cbase = df[df.setting == "plain + CSLS"].set_index(["config", "direction", "seed"])["R@10"]
    m = df.groupby(["config", "direction", "setting", "dial", "mode", "lambda", "csls"], sort=False, dropna=False)[
        ["dR", "dR1", "dskew", "dgap", "R@10"]].agg(["mean", "std"]).reset_index()
    m.columns = [" ".join(c).strip() if isinstance(c, tuple) else c for c in m.columns]
    curves = df[["config", "direction"]].drop_duplicates().values.tolist()
    get = lambda name, direction, s: m[(m.config == name) & (m.direction == direction) & (m.setting == s)].iloc[0]

    lines, verdict = [], {}

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("\n================ E5b: claims re-tested on the fresh holdout (pre-registered) ================")
    log("Plain R@10 per curve: " + "; ".join(f"{c[0]} {c[1]} {get(*c, 'plain')['R@10 mean']:.2f}" for c in curves))

    ok = sum(abs(get(*c, "mean|candidate|1.0")["dR mean"]) < abs(get(*c, "mean|query|1.0")["dR mean"]) for c in curves)
    verdict["C1"] = ok >= 5
    log(f"\nC1 |ΔR@10| candidate < query at λ = 1: {ok}/6 (need ≥ 5)")

    q1 = [get(*c, "mean|query|1.0")["dR mean"] for c in curves]
    best = max(get(*c, f"mean|{md}|1.0")["dR mean"] for c in curves for md in MODES)
    verdict["C2"] = np.mean(q1) <= 0 and best <= 0.5
    log(f"C2 mean dial: mean ΔR@10 at query λ = 1 is {np.mean(q1):+.2f} (need ≤ 0); largest gain at λ = 1, "
        f"any mode {best:+.2f} (need ≤ +0.5)")

    g = [get(*c, E2B)["dR mean"] for c in curves]
    verdict["C3"] = np.mean(g) > 0 and sum(x > 0 for x in g) >= 4
    log(f"C3 E2b dial: mean ΔR@10 {np.mean(g):+.2f} (need > 0), positive on {sum(x > 0 for x in g)}/6 (need ≥ 4)")

    cs = [get(*c, "plain + CSLS")["dR mean"] for c in curves]
    verdict["C4"] = all(x > 0 for x in cs)
    log(f"C4 CSLS gain: " + " ".join(f"{x:+.2f}" for x in cs) + " (need > 0 on all 6)")

    st = [get(*c, E2B + " + CSLS")["R@10 mean"] - get(*c, "plain + CSLS")["R@10 mean"] for c in curves]
    verdict["C5"] = np.mean(st) <= 0.1
    log(f"C5 E2b dial on top of CSLS: mean {np.mean(st):+.2f} (need ≤ +0.1)")

    pts = m[(~m.csls.astype(bool)) & m.setting.isin([s[0] for s in settings(E4_LAMBDAS) if not s[5] and s[0] != "plain"])]
    rh, rg = spearmanr(pts["dskew mean"], pts["dR mean"])[0], spearmanr(pts["dgap mean"], pts["dR mean"])[0]
    verdict["C6"] = rh <= -0.5 and abs(rh) > abs(rg)
    log(f"C6 Spearman(Δskew, ΔR@10) {rh:+.3f} (need ≤ -0.5); Spearman(Δgap, ΔR@10) {rg:+.3f} (hubness stronger)")

    e3 = Path(cfg["runs_dir"]) / "results" / "e3" / "e3_predictions.csv"
    if e3.exists():
        pred = pd.read_csv(e3)
        sw = m[(m.dial == "mean") & (~m.csls.astype(bool))].copy()
        obs = []
        for c in curves:
            for md in MODES:
                obs.append({"config": c[0], "direction": c[1], "mode": md, "lambda": 0.0, "dR@10 mean": 0.0, "dR@10 std": 0.0,
                            "dR@1 mean": 0.0, "dR@1 std": 0.0})
        for _, r in sw[sw["mode"].isin(MODES)].iterrows():
            obs.append({"config": r.config, "direction": r.direction, "mode": r["mode"], "lambda": round(r["lambda"], 1),
                        "dR@10 mean": r["dR mean"], "dR@10 std": r["dR std"], "dR@1 mean": r["dR1 mean"], "dR@1 std": r["dR1 std"]})
        obs = pd.DataFrame(obs)
        pred["lambda"] = pred["lambda"].round(1)
        sc = {rule: score(pred[pred.rule == rule], obs, "dR@10") for rule in ("P1", "P2", "B1")}
        verdict["C7"] = sc["P2"]["spearman"] >= 0.5 and sc["P2"]["spearman"] > sc["P1"]["spearman"]
        log(f"C7 E3 forecasts vs fresh curves (ΔR@10): Spearman P2 {sc['P2']['spearman']:+.3f}, P1 {sc['P1']['spearman']:+.3f}, "
            f"B1 {sc['B1']['spearman']:+.3f}; sign accuracy P2 {sc['P2']['sign accuracy']:.2f}, P1 {sc['P1']['sign accuracy']:.2f} "
            f"(need P2 ρ ≥ 0.5 and > P1)")
    else:
        log(f"C7 skipped: {e3} not found")

    log("\nSummary: " + "  ".join(f"{k} {'CONFIRMED' if v else 'NOT CONFIRMED'}" for k, v in verdict.items()))
    (out / "e5b_verdicts.txt").write_text("\n".join(lines) + "\n")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
