"""E4b: how CSLS helps. Plain vs plain + CSLS on test: which hubs it demotes, whether training data spots
them, and where the rescued true partners come from. Implements docs/E4B_PREREGISTRATION.md.

Output: $DTG_DATA/runs/results/e4b/  (e4b_pools.csv: one row per config/seed/direction/pool; e4b_verdicts.txt)
Usage:  python scripts/e4b_csls.py
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtg.bridge import CSLS_K, Store                                     # noqa: E402
from dtg.config import load_config                                       # noqa: E402
from dtg.leakage import load_split                                       # noqa: E402
from dtg.retrieval import csls_penalty, make_pools                       # noqa: E402

K, HUB_FRAC = 10, 0.01


def topk(s):
    return np.argpartition(-s, K - 1, axis=1)[:, :K]


def pool_stats(Q, C, pen):
    """All E4b quantities for one pool. Q[i] and C[i] are a true pair."""
    n = len(C)
    s = Q @ C.T
    out = {}
    tops = {"plain": topk(s), "csls": topk(s - pen[None, :])}
    N = {m: np.bincount(t.ravel(), minlength=n) for m, t in tops.items()}
    nh = max(1, int(round(HUB_FRAC * n)))
    hubs = {m: set(np.argsort(-N[m], kind="stable")[:nh]) for m in N}
    hit = {m: (tops[m] == np.arange(n)[:, None]).any(1) for m in tops}
    out["jaccard"] = len(hubs["plain"] & hubs["csls"]) / len(hubs["plain"] | hubs["csls"])
    old = np.array(sorted(hubs["plain"]))
    out["plain-hub slots plain %"] = N["plain"][old].sum() / (n * K) * 100
    out["plain-hub slots csls %"] = N["csls"][old].sum() / (n * K) * 100
    out["penalty vs N10 rho"] = float(spearmanr(pen, N["plain"])[0])
    anti = N["plain"] == 0
    rescued, lost = hit["csls"] & ~hit["plain"], hit["plain"] & ~hit["csls"]
    out["antihub %"] = anti.mean() * 100
    out["rescued"], out["lost"] = int(rescued.sum()), int(lost.sum())
    out["rescued from antihub %"] = anti[rescued].mean() * 100 if rescued.any() else np.nan
    had_hub = np.isin(tops["plain"], old).any(1)
    out["rescued with plain hub in top10 %"] = had_hub[rescued].mean() * 100 if rescued.any() else np.nan
    out["all with plain hub in top10 %"] = had_hub.mean() * 100
    out["R@10 plain"], out["R@10 csls"] = hit["plain"].mean() * 100, hit["csls"].mean() * 100
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--seeds", nargs="*", type=int)
    args = p.parse_args()
    cfg = load_config(args.config)
    ev = cfg["eval"]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    out = Path(cfg["runs_dir"]) / "results" / "e4b"
    out.mkdir(parents=True, exist_ok=True)
    ids = load_split(cfg, "test", ev.get("leakage_threshold", 0.95))
    pools = make_pools(ids, ev["pool_size"], ev["n_pools"])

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
            X, Y = S.test(enc["image"], iseed, ids), S.test(enc["audio"], seed, ids)
            dirs = {"image->audio": (X, Y, S.train(enc["image"], iseed)["bank"]),
                    "audio->image": (Y, X, S.train(enc["audio"], seed)["bank"])}
            for direction, (Q, C, bank) in dirs.items():
                pen = csls_penalty(C, bank, CSLS_K)
                for i, pl in enumerate(pools):
                    rows.append({"config": name, "direction": direction, "seed": seed, "pool": i,
                                 **pool_stats(Q[pl], C[pl], pen[pl])})
        print(f"  {name}: {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "e4b_pools.csv", index=False)

    m = df.groupby(["config", "direction"], sort=False).mean(numeric_only=True).drop(columns=["seed", "pool"])
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("\n================ E4b verdicts (pre-registered, exploratory) ================")
    f1 = int((m["jaccard"] < 0.5).sum())
    drop = 1 - m["plain-hub slots csls %"] / m["plain-hub slots plain %"]
    f2 = int((drop >= 0.5).sum())
    f3 = int((m["penalty vs N10 rho"] >= 0.5).sum())
    ratio = m["rescued from antihub %"] / m["antihub %"]
    f4 = int((ratio >= 2).sum())
    for (name, direction), r in m.iterrows():
        log(f"  {name:34s} {direction:13s} R@10 {r['R@10 plain']:5.2f} -> {r['R@10 csls']:5.2f} | hub overlap "
            f"{r['jaccard']:.2f} | old-hub slots {r['plain-hub slots plain %']:4.1f}% -> {r['plain-hub slots csls %']:4.1f}% | "
            f"penalty~N10 ρ {r['penalty vs N10 rho']:+.2f} | rescued {r['rescued']:5.1f} lost {r['lost']:5.1f} per pool, "
            f"{r['rescued from antihub %']:4.1f}% from antihubs (base {r['antihub %']:4.1f}%) | "
            f"rescued with old hub in plain top10 {r['rescued with plain hub in top10 %']:4.1f}% (all {r['all with plain hub in top10 %']:4.1f}%)")
    log(f"\nF1 hubs replaced (overlap < 0.5):                 {f1}/6 -> {'PASS' if f1 >= 5 else 'FAIL'}")
    log(f"F2 old hubs demoted (slot share at least halved): {f2}/6 -> {'PASS' if f2 >= 5 else 'FAIL'}")
    log(f"F3 training penalty predicts test hubs (ρ ≥ 0.5): {f3}/6 -> {'PASS' if f3 == 6 else 'FAIL'}")
    log(f"F4 rescues come from antihubs (≥ 2× base rate):  {f4}/6 -> {'PASS' if f4 >= 5 else 'FAIL'}")
    (out / "e4b_verdicts.txt").write_text("\n".join(lines) + "\n")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
