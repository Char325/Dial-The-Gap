"""Encode every dataset once with every frozen encoder and save the features.

What gets encoded (encoder names come from configs/default.yaml):
  image encoders (clip_b32, clip_l14): the images of coco_train, coco_val, vggsound_test
  audio encoders (laion_clap):         the audio of audiocaps_train/val/test, vggsound_test
  every encoder, incl. the anchor:     the captions of every dataset (cheap, and lets you
                                       try a different anchor later without re-encoding)
VGGSound training shards (vggsound_train_shardXX.csv) are picked up automatically once they exist.

Output: $DTG_DATA/features/<encoder>/<dataset>.<modality>.npz, holding
  ids   : the item id of each row. For text this is the image/clip the caption describes,
          so ids repeat (about 5 captions per COCO image).
  feats : raw features (not normalized), stored as float16 to halve disk use.
Finished outputs are skipped, so the job can simply be resubmitted after a crash or timeout.

Usage:
  python scripts/encode.py                                                    # everything
  python scripts/encode.py --encoders clip_b32 --datasets coco_val --limit 64 # quick test
"""
import argparse
import glob
import io
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")    # tokenizers + forked workers otherwise warn

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtg.config import feature_path, load_config          # noqa: E402
from dtg.encoders import MODELS, fit_audio, load_encoder   # noqa: E402

BATCH = {"image": 256, "audio": 64, "text": 1024}


# ---------------------------------------------------------------- what each dataset contains
def discover(manifests_dir):
    """Map dataset name -> (manifest csv, {modality: how to load it})."""
    found = {}
    for split in ("train", "val"):
        found[f"coco_{split}"] = ("coco", {"image": "path"})
    for split in ("train", "val", "test"):
        found[f"audiocaps_{split}"] = ("audiocaps", {"audio": "parquet"})
    found["vggsound_test"] = ("vggsound", {"image": "image_path", "audio": "audio_path"})
    for f in sorted(glob.glob(os.path.join(manifests_dir, "vggsound_train_shard*.csv"))):
        found[Path(f).stem] = ("vggsound", {"image": "image_path", "audio": "audio_path"})

    out = {}
    for name, (_, sources) in found.items():
        csv = os.path.join(manifests_dir, f"{name}.csv")
        if os.path.exists(csv):
            out[name] = (csv, {**sources, "text": "caption"})
    return out


# ---------------------------------------------------------------- data loading (runs in workers)
class ImageFiles(Dataset):
    def __init__(self, ids, paths):
        self.ids, self.paths = ids, paths

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        from PIL import Image
        return self.ids[i], Image.open(self.paths[i]).convert("RGB")


class WavFiles(Dataset):
    def __init__(self, ids, paths):
        self.ids, self.paths = ids, paths

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        import soundfile as sf
        wav, sr = sf.read(self.paths[i], dtype="float32")
        return self.ids[i], fit_audio(wav, sr)


class ParquetAudio(IterableDataset):
    """AudioCaps audio lives inside the parquet files. Each worker reads whole files,
    so every file is opened once; items come back in no fixed order (ids travel with them)."""

    def __init__(self, df):
        self.groups = [(f, list(zip(g["row"], g["id"]))) for f, g in df.groupby("parquet")]

    def __iter__(self):
        import pyarrow.parquet as pq
        import soundfile as sf
        w = get_worker_info()
        groups = self.groups if w is None else self.groups[w.id::w.num_workers]
        for path, items in groups:
            col = pq.read_table(path, columns=["audio"]).column("audio").to_pylist()
            for row, cid in items:
                wav, sr = sf.read(io.BytesIO(col[row]["bytes"]), dtype="float32")
                yield cid, fit_audio(wav, sr)


class Captions(Dataset):
    def __init__(self, ids, texts):
        self.ids, self.texts = ids, texts

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.texts[i]


class Collate:
    """Turns a list of (id, item) into (ids, model inputs). Runs inside the loader workers."""

    def __init__(self, encoder, modality):
        self.encoder, self.modality = encoder, modality

    def __call__(self, batch):
        ids = [b[0] for b in batch]
        return ids, self.encoder.prepare(self.modality, [b[1] for b in batch])


def make_dataset(df, modality, source):
    if modality == "text":
        return Captions(df["id"].tolist(), df["caption"].astype(str).tolist())
    items = df.drop_duplicates("id")                    # each image / clip once
    if modality == "image":
        return ImageFiles(items["id"].tolist(), items[source].tolist())
    if source == "parquet":
        return ParquetAudio(items)
    return WavFiles(items["id"].tolist(), items[source].tolist())


# ---------------------------------------------------------------- main loop
def encode_one(encoder, ds, modality, workers, total):
    loader = DataLoader(ds, batch_size=BATCH[modality], num_workers=workers,
                        collate_fn=Collate(encoder, modality), pin_memory=torch.cuda.is_available())
    ids, feats, t0 = [], [], time.time()
    for k, (bids, inputs) in enumerate(loader, 1):
        feats.append(encoder.embed(modality, inputs))
        ids.extend(str(i) for i in bids)
        if k % 50 == 0:
            rate = len(ids) / (time.time() - t0)
            print(f"      {len(ids)}/{total}  ({rate:.0f}/s, ~{(total - len(ids)) / max(rate, 1e-9) / 60:.1f} min left)",
                  flush=True)
    return np.array(ids), np.concatenate(feats).astype(np.float16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--encoders", nargs="*", help="default: anchor + every encoder in encoder_pairs")
    p.add_argument("--datasets", nargs="*", help="default: every manifest that exists")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--limit", type=int, default=None,
                   help="test mode: first N items per dataset, written to features/_test/")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.limit:
        cfg["features_dir"] = os.path.join(cfg["features_dir"], "_test")

    if args.encoders:
        names = args.encoders
    else:
        names = [cfg["anchor"]]
        for pair in cfg["encoder_pairs"].values():
            names += [pair["image"], pair["audio"]]
        names = list(dict.fromkeys(names))               # unique, keep order

    datasets = discover(cfg["manifests_dir"])
    if args.datasets:
        datasets = {k: v for k, v in datasets.items() if k in args.datasets}
    print("encoders:", names)
    print("datasets:", list(datasets))
    print("device:", "cuda (" + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "cpu")

    for name in names:
        family = MODELS[name][0]
        jobs = []
        for ds_name, (csv, sources) in datasets.items():
            for modality, source in sources.items():
                if modality == "text" or (modality == "image") == (family == "clip"):
                    out = feature_path(cfg, name, ds_name, modality)
                    if out.exists() and not args.overwrite:
                        print(f"[{name}] {ds_name}.{modality}: exists, skipping")
                        continue
                    jobs.append((ds_name, csv, modality, source, out))
        if not jobs:
            continue

        print(f"\n[{name}] loading {MODELS[name][1]}", flush=True)
        encoder = load_encoder(name)
        for ds_name, csv, modality, source, out in jobs:
            df = pd.read_csv(csv, dtype={"id": str})
            if args.limit:
                keep = df["id"].drop_duplicates().iloc[: args.limit]
                df = df[df["id"].isin(keep)]
            ds = make_dataset(df, modality, source)
            total = len(df) if modality == "text" else df["id"].nunique()
            workers = min(args.workers, 2) if modality == "text" else args.workers
            print(f"[{name}] {ds_name}.{modality}: {total} items", flush=True)
            t0 = time.time()
            ids, feats = encode_one(encoder, ds, modality, workers, total)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".tmp.npz")
            np.savez(tmp, ids=ids, feats=feats)
            os.replace(tmp, out)                           # only complete files get the final name
            print(f"    -> {out}  shape {feats.shape}, {time.time() - t0:.0f}s", flush=True)
        del encoder
        torch.cuda.empty_cache()

    print("\nAll done.")


if __name__ == "__main__":
    main()

