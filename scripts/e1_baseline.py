"""E1: how well does image<->audio retrieval emerge through the text bridge, and how big is the gap?

For every encoder pair in configs/default.yaml:
  1. Project VGGSound test frames through the image head and test audio through the audio head.
     Neither head ever saw an image-audio pair.
  2. Measure each modality's gap and residual against the anchor text, on TRAINING pairs only
     (COCO train for images, AudioCaps train for audio):  ||Delta||, tr Cov, ||Delta||^2 / tr Cov.
  3. Score image->audio and audio->image recall@1/5/10 with the shared evaluation (retrieval.py).

Methods, per seed:
  plain                   the bridge as trained (lambda = 0)
  shift (λ=1)             each modality shifted by its own Delta toward the anchor
  c3 centering            each modality centered on its own training mean (C3-style)
  plain + CSLS            hubness correction; candidate popularity measured on training queries only
  native image            (pairs whose image encoder is the anchor, e.g. CLIP B/32) CLIP's own image
                          vectors, no image head: they already live in the anchor's text space
  native image + CSLS
Methods over all seeds at once (one run, no spread):
  ensemble                each clip's projected vectors averaged over the seeds, renormalized
  ensemble + CSLS
  native image + ens. audio, and + CSLS (pairs where native applies)

Splits (--split): dev = 2,000 clips for choosing settings; test = the rest, for reported numbers;
all = every clip that passed the leakage check. Compare and tune on dev; run test once per final setting.

Output, under $DTG_DATA/runs/results/e1/<split>/:
  e1_runs.csv     one row per (pair, seed, method)
  e1_summary.csv  mean and std over seeds
  e1_gap.csv      gap, residual and diagnostics per (pair, seed)
and $DTG_DATA/runs/results/e1/stats_<encoder>_seed<s>.npz (Delta and training mean, reused by E2/E3).

Usage:  python scripts/e1_baseline.py [--split dev|test|all]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtg.bridge import CSLS_K, Store, ensemble                           # noqa: E402
from dtg.config import load_config                                       # noqa: E402
from dtg.geometry import center, shift                                   # noqa: E402
from dtg.leakage import load_split                                       # noqa: E402
from dtg.retrieval import bias_spread, csls_penalty, evaluate, make_pools  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    p.add_argument("--seeds", nargs="*", type=int)
    p.add_argument("--pairs", nargs="*", help="encoder pair names from the config (default: all)")
    args = p.parse_args()

    cfg = load_config(args.config)
    ev = cfg["eval"]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    pairs = {k: v for k, v in cfg["encoder_pairs"].items() if not args.pairs or k in args.pairs}
    root = Path(cfg["runs_dir"]) / "results" / "e1"
    out = root / args.split
    out.mkdir(parents=True, exist_ok=True)

    ids = load_split(cfg, args.split, ev.get("leakage_threshold", 0.95))
    pools = make_pools(ids, ev["pool_size"], ev["n_pools"])
    chance = 100 / len(pools[0])
    print(f"split '{args.split}': {len(ids)} clips, {len(pools)} pools of {len(pools[0])} (chance R@1 = {chance:.2f}%)")

    S, runs, gaps = Store(cfg), [], []

    def score(pair, enc, seed, method, X, Y, bank_X=None, bank_Y=None):
        """Evaluate one method; with banks, also its CSLS-corrected version."""
        base = {"pair": pair, "image_enc": enc["image"], "audio_enc": enc["audio"], "seed": seed}
        r = evaluate(X, Y, pools, ev["ks"])
        runs.append({**base, "method": method, **r})
        if bank_X is not None:
            rc = evaluate(X, Y, pools, ev["ks"], pen_aud=csls_penalty(Y, bank_X, CSLS_K),
                          pen_img=csls_penalty(X, bank_Y, CSLS_K))
            runs.append({**base, "method": method + " + CSLS", **rc})
        return r

    for pair, enc in pairs.items():
        t0 = time.time()
        native = enc["image"] == cfg["anchor"]
        if native:
            An, Xn = S.train(enc["image"], None), S.test(enc["image"], None, ids)
        Xs, Ys, bXs, bYs = [], [], [], []
        for seed in seeds:
            A, B = S.train(enc["image"], seed), S.train(enc["audio"], seed)
            X, Y = S.test(enc["image"], seed, ids), S.test(enc["audio"], seed, ids)
            Xs.append(X); Ys.append(Y); bXs.append(A["bank"]); bYs.append(B["bank"])
            for e, st in ((enc["image"], A), (enc["audio"], B)):
                np.savez(root / f"stats_{e}_seed{seed}.npz", delta=st["delta"], mu=st["mu"],
                         gap=st["gap"], resid=st["resid"])

            plain = score(pair, enc, seed, "plain", X, Y, A["bank"], B["bank"])
            score(pair, enc, seed, "shift (λ=1)", shift(X, 1.0, A["delta"]), shift(Y, 1.0, B["delta"]))
            score(pair, enc, seed, "c3 centering", center(X, A["mu"]), center(Y, B["mu"]))
            if native:
                score(pair, enc, seed, "native image", Xn, Y, An["bank"], B["bank"])

            row = {
                "pair": pair, "seed": seed,
                "image gap ||Δ_A||": A["gap"], "image resid tr Cov": A["resid"], "image ratio": A["ratio"],
                "audio gap ||Δ_B||": B["gap"], "audio resid tr Cov": B["resid"], "audio ratio": B["ratio"],
                "test image-audio mean gap": float(np.linalg.norm(X.mean(0) - Y.mean(0))),
                "image->audio bias spread": bias_spread(A["delta"], Y, pools),
                "audio->image bias spread": bias_spread(B["delta"], X, pools),
                "image->audio score spread": plain["image->audio score spread"],
                "audio->image score spread": plain["audio->image score spread"],
            }
            if native:
                row.update({"native image gap": An["gap"], "native image resid": An["resid"],
                            "native image ratio": An["ratio"]})
            gaps.append(row)

        Xe, Ye, bXe, bYe = ensemble(Xs), ensemble(Ys), ensemble(bXs), ensemble(bYs)
        score(pair, enc, "ens", "ensemble", Xe, Ye, bXe, bYe)
        if native:
            score(pair, enc, "ens", "native image + ens. audio", Xn, Ye, An["bank"], bYe)
        print(f"  {pair}: done in {time.time() - t0:.0f}s", flush=True)

    runs, gaps = pd.DataFrame(runs), pd.DataFrame(gaps)
    runs.to_csv(out / "e1_runs.csv", index=False)
    gaps.to_csv(out / "e1_gap.csv", index=False)
    metrics = [c for c in runs.columns if "R@" in c or "margin" in c or "spread" in c]
    summary = runs.groupby(["pair", "method"], sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m} {s}" for m, s in summary.columns]
    summary.reset_index().to_csv(out / "e1_summary.csv", index=False)

    # ---- printed tables
    ks = ev["ks"]
    print(f"\nRecall (%) on '{args.split}', mean ± std over {len(seeds)} seeds "
          f"(ensemble rows are one run); chance R@1 = {chance:.2f}%")
    for d in ("image->audio", "audio->image"):
        print(f"\n  {d}")
        print(f"  {'pair':20s} {'method':34s} " + " ".join(f"{'R@' + str(k):>11s}" for k in ks))
        for (pair, method), g in runs.groupby(["pair", "method"], sort=False):
            cells = []
            for k in ks:
                v = g[f"{d} R@{k}"]
                cells.append(f"{v.mean():5.1f} ± {v.std(ddof=0):3.1f}" if len(v) > 1 else f"{v.mean():5.1f}      ")
            print(f"  {pair:20s} {method:34s} " + " ".join(cells))

    print("\nGap and residual on training pairs (mean over seeds)")
    for pair, row in gaps.groupby("pair", sort=False).mean(numeric_only=True).iterrows():
        print(f"  {pair}")
        print(f"    image (head):   ||Δ|| {row['image gap ||Δ_A||']:.3f}  tr Cov {row['image resid tr Cov']:.3f}  "
              f"ratio {row['image ratio']:.2f}")
        if "native image gap" in row and not np.isnan(row["native image gap"]):
            print(f"    image (native): ||Δ|| {row['native image gap']:.3f}  tr Cov {row['native image resid']:.3f}  "
                  f"ratio {row['native image ratio']:.2f}")
        print(f"    audio (head):   ||Δ|| {row['audio gap ||Δ_B||']:.3f}  tr Cov {row['audio resid tr Cov']:.3f}  "
              f"ratio {row['audio ratio']:.2f}")
        print(f"    test image-audio mean gap {row['test image-audio mean gap']:.3f}")
        print(f"    bias spread vs score spread:  image->audio {row['image->audio bias spread']:.4f} vs "
              f"{row['image->audio score spread']:.4f} | audio->image {row['audio->image bias spread']:.4f} vs "
              f"{row['audio->image score spread']:.4f}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
