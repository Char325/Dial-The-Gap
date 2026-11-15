"""Build AudioCaps manifests from the OpenSound/AudioCaps parquet files.

The audio stays inside the parquet files; the manifest records where to find it
(parquet file + row), so nothing is copied.

Reads   $DTG_RAW/audiocaps/data/{train,validation,test}-*.parquet
Writes  $DTG_DATA/manifests/audiocaps_{train,val,test}.csv
        columns: id, youtube_id, start_time, caption, audiocap_id, parquet, row
        id = "<youtube_id>_<start_time>" identifies the clip. Train has 1 caption per clip;
        val/test have ~5, so several rows share an id (and the audio is stored once per row).

Note: audio in this mirror is 24 kHz; encode.py resamples to 48 kHz for CLAP.

Usage:  python scripts/data/prep_audiocaps.py
"""
import argparse
import glob
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

SPLITS = {"train": "train", "val": "validation", "test": "test"}
COLS = ["audiocap_id", "youtube_id", "start_time", "caption"]   # everything except the audio bytes


def build(files):
    parts = []
    for f in files:
        t = pq.read_table(f, columns=COLS).to_pandas()
        t["parquet"] = f
        t["row"] = range(len(t))
        parts.append(t)
    df = pd.concat(parts, ignore_index=True)
    df["id"] = df["youtube_id"] + "_" + df["start_time"].astype(str)
    df["caption"] = df["caption"].str.split().str.join(" ")
    return df[["id", "youtube_id", "start_time", "caption", "audiocap_id", "parquet", "row"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=os.path.join(os.environ["DTG_RAW"], "audiocaps", "data"))
    p.add_argument("--out", default=os.path.join(os.environ["DTG_DATA"], "manifests"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for name, prefix in SPLITS.items():
        files = sorted(glob.glob(os.path.join(args.raw, f"{prefix}-*.parquet")))
        if not files:
            print(f"[{name}] skipped: no {prefix}-*.parquet files")
            continue
        df = build(files)
        df.to_csv(out / f"audiocaps_{name}.csv", index=False)
        print(f"[{name}] {len(files)} files, {df['id'].nunique()} clips, {len(df)} captions "
              f"-> {out / f'audiocaps_{name}.csv'}")


if __name__ == "__main__":
    main()

