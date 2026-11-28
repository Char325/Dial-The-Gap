"""Score any method's VGGSound test embeddings with the project's shared evaluation.

For comparing another pipeline (e.g. Charu's C-MCR-style bridge) with ours on identical terms:
same evaluation clips (after the leakage check), same 1,000-candidate pools, same recall@k.

Input: an .npz file with
  ids    (n,)    clip ids exactly as in $DTG_DATA/manifests/vggsound_test.csv (e.g. vggtest_003_0117)
  image  (n, d)  the method's vector for each clip's frame
  audio  (n, d)  the method's vector for each clip's audio, in the same space
It must cover every id of the chosen split (extra ids are ignored). Vectors are normalized
here, so they need not be unit length.

Usage:  python scripts/eval_external.py path/to/embeddings.npz [--name "C-MCR bridge"] [--split dev|test]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtg.config import load_config                  # noqa: E402
from dtg.heads import l2n                            # noqa: E402
from dtg.leakage import load_split                   # noqa: E402
from dtg.retrieval import evaluate, make_pools       # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npz")
    p.add_argument("--name", default=None)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--split", default="dev", choices=["dev", "test", "all"],
                   help="dev for comparing settings; test for reported numbers")
    args = p.parse_args()

    cfg = load_config(args.config)
    ev = cfg["eval"]
    eval_ids = load_split(cfg, args.split, ev.get("leakage_threshold", 0.95))
    z = np.load(args.npz, allow_pickle=False)
    index = {str(k): i for i, k in enumerate(z["ids"])}
    missing = [k for k in eval_ids if k not in index]
    if missing:
        raise SystemExit(f"{len(missing)} evaluation clips are missing from {args.npz} "
                         f"(first: {missing[:3]}). Embed every id in vggsound_test_eval_ids.txt.")
    rows = [index[k] for k in eval_ids]
    img, aud = l2n(z["image"][rows].astype(np.float32)), l2n(z["audio"][rows].astype(np.float32))

    pools = make_pools(eval_ids, ev["pool_size"], ev["n_pools"])
    r = evaluate(img, aud, pools, ev["ks"])
    print(f"{args.name or Path(args.npz).stem} on '{args.split}': {len(eval_ids)} clips, "
          f"{len(pools)} pools of {len(pools[0])}")
    for d in ("image->audio", "audio->image"):
        print(f"  {d}: " + "  ".join(f"R@{k} {r[f'{d} R@{k}']:.1f}" for k in ev["ks"]))


if __name__ == "__main__":
    main()
