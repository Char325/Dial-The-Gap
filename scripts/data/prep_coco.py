"""Build COCO caption manifests.

Reads   $DTG_RAW/coco/annotations/captions_{train,val}2017.json and the image folders.
Writes  $DTG_DATA/manifests/coco_train.csv and coco_val.csv
        columns: id, path, caption   (one row per caption, ~5 per image; id = COCO image id)

Usage:  python scripts/data/prep_coco.py
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

SPLITS = {"train": "train2017", "val": "val2017"}


def build(raw, split_dir):
    ann = raw / "annotations" / f"captions_{split_dir}.json"
    with open(ann) as f:
        data = json.load(f)
    files = {img["id"]: img["file_name"] for img in data["images"]}
    rows = [
        {"id": a["image_id"],
         "path": str(raw / split_dir / files[a["image_id"]]),
         "caption": " ".join(a["caption"].split())}          # tidy whitespace / newlines
        for a in data["annotations"]
    ]
    return pd.DataFrame(rows).sort_values(["id", "caption"]).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=os.path.join(os.environ["DTG_RAW"], "coco"))
    p.add_argument("--out", default=os.path.join(os.environ["DTG_DATA"], "manifests"))
    args = p.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for name, split_dir in SPLITS.items():
        if not (raw / "annotations" / f"captions_{split_dir}.json").exists():
            print(f"[{name}] skipped: no captions file")
            continue
        df = build(raw, split_dir)
        exists = df.drop_duplicates("id")["path"].map(os.path.exists)
        if not exists.all():
            print(f"[{name}] WARNING: {(~exists).sum()} images listed in captions are missing on disk; dropping them")
            keep = set(df.drop_duplicates("id")[exists.values]["id"])
            df = df[df["id"].isin(keep)]
        df.to_csv(out / f"coco_{name}.csv", index=False)
        print(f"[{name}] {df['id'].nunique()} images, {len(df)} captions -> {out / f'coco_{name}.csv'}")


if __name__ == "__main__":
    main()

