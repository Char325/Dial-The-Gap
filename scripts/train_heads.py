"""Train the bridge heads: image -> anchor text space and audio -> anchor text space.

For every image encoder and audio encoder in configs/default.yaml, and every seed:
  image heads learn from COCO train (validated on COCO val)
  audio heads learn from AudioCaps train (validated on AudioCaps val)
The targets are the anchor's caption vectors (cfg anchor, e.g. clip_b32 text), which never change.
A head is trained once per (encoder, seed) and shared by every pair that uses that encoder.

Output, under $DTG_DATA/runs/heads/:
  <encoder>_to_<anchor>_seed<s>.pt     the trained head (best validation epoch)
  <encoder>_to_<anchor>_seed<s>.json   per-epoch loss and validation R@1
  summary.csv                          one line per head
Finished heads are skipped, so the job can be resubmitted.

Usage:
  python scripts/train_heads.py                                  # all encoders, all seeds
  python scripts/train_heads.py --encoders clip_b32 --seeds 0 --epochs 2   # quick test
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtg.config import load_config, load_features   # noqa: E402
from dtg.encoders import MODELS                       # noqa: E402
from dtg.heads import train_bridge_head               # noqa: E402

DATA = {"image": ("coco_train", "coco_val"), "audio": ("audiocaps_train", "audiocaps_val")}


def pairs_for(cfg, encoder, dataset, modality):
    """Items from `encoder`, captions from the anchor, and the link between them."""
    item_ids, items = load_features(cfg, encoder, dataset, modality)
    text_ids, texts = load_features(cfg, cfg["anchor"], dataset, "text")
    index = {k: i for i, k in enumerate(item_ids)}
    keep = np.array([k in index for k in text_ids])
    if not keep.all():
        print(f"    note: {(~keep).sum()} captions have no matching {modality}; dropped")
    return {"items": items, "texts": texts[keep],
            "text_item": np.array([index[k] for k in text_ids[keep]])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--encoders", nargs="*", help="default: every image/audio encoder in encoder_pairs")
    p.add_argument("--seeds", nargs="*", type=int, help="default: seeds in the config")
    p.add_argument("--epochs", type=int, help="override heads.epochs (e.g. for a quick test)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    hp = dict(cfg["heads"])
    if args.epochs:
        hp["epochs"] = args.epochs
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    if args.encoders:
        encoders = args.encoders
    else:
        encoders = list(dict.fromkeys(e for pair in cfg["encoder_pairs"].values()
                                      for e in (pair["image"], pair["audio"])))
    out_dir = Path(cfg["runs_dir"]) / "heads"
    if args.epochs:                                      # shortened runs never overwrite real heads
        out_dir = out_dir / "_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"anchor: {cfg['anchor']}  encoders: {encoders}  seeds: {seeds}  out: {out_dir}")
    print("hyperparameters:", hp)

    for enc in encoders:
        modality = "image" if MODELS[enc][0] == "clip" else "audio"
        train_set, val_set = DATA[modality]
        todo = [s for s in seeds
                if args.overwrite or not (out_dir / f"{enc}_to_{cfg['anchor']}_seed{s}.pt").exists()]
        if not todo:
            print(f"\n[{enc}] all seeds done, skipping")
            continue
        print(f"\n[{enc}] {modality} head: train {train_set}, validate {val_set}")
        train = pairs_for(cfg, enc, train_set, modality)
        val = pairs_for(cfg, enc, val_set, modality)
        print(f"    train: {len(train['items'])} items, {len(train['texts'])} captions | "
              f"val: {len(val['items'])} items, {len(val['texts'])} captions")

        for seed in todo:
            name = f"{enc}_to_{cfg['anchor']}_seed{seed}"
            print(f"  seed {seed}")
            t0 = time.time()
            head, hist = train_bridge_head(train, val, hp, seed)
            best = max(hist, key=lambda h: h["text->item R@1"] + h["item->text R@1"])
            head.save(out_dir / f"{name}.pt", encoder=enc, anchor=cfg["anchor"], modality=modality,
                      seed=seed, train=train_set, hp=hp, best_epoch=best["epoch"])
            (out_dir / f"{name}.json").write_text(json.dumps({"hp": hp, "history": hist}, indent=1))
            print(f"    saved {name}.pt  (best epoch {best['epoch']}, {time.time() - t0:.0f}s)")

            row = {"head": name, "encoder": enc, "modality": modality, "seed": seed,
                   "best_epoch": best["epoch"], "val_text->item_R@1": round(best["text->item R@1"], 2),
                   "val_item->text_R@1": round(best["item->text R@1"], 2)}
            summary = out_dir / "summary.csv"
            old = pd.read_csv(summary) if summary.exists() else pd.DataFrame()
            if len(old):
                old = old[old["head"] != name]
            pd.concat([old, pd.DataFrame([row])]).sort_values("head").to_csv(summary, index=False)

    print("\nAll done.")


if __name__ == "__main__":
    main()
