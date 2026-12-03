"""Extract frame + 48 kHz mono audio for VGGSound clips from one Loie/VGGSound shard.

Each shard (vggsound_XX.tar.gz, ~17 GB, ~10k clips) holds mp4 files named
    .../VGGSound_final/video/<youtube_id>_<start, 6 digits>.mp4
vggsound.csv gives each clip's label and official split, so only clips of the requested
split are kept (default: train, for E5). Clips whose YouTube ID appears in AudioCaps are
dropped too, so E5 training never shares a video with the audio-text training data.

Reads   $DTG_RAW/vggsound/vggsound_XX.tar.gz   (download it first, see slurm/prep_vggsound_train.sbatch)
        $DTG_RAW/vggsound/vggsound.csv
        $DTG_DATA/manifests/audiocaps_*.csv    (optional, for the AudioCaps ID filter)
Writes  $DTG_RAW/vggsound/<split>_extracted/{frames,audio}/<youtube_id>_<start>.{jpg,wav}
        $DTG_DATA/manifests/vggsound_<split>_shardXX.csv
        columns: id, youtube_id, start_time, image_path, audio_path, label_name, caption, shard

Needs ffmpeg:  module load ffmpeg/7.1-7dmq
Resumable: clips already extracted are skipped.

Usage:  python scripts/data/prep_vggsound_train.py --shard 0 --workers 8
        python scripts/data/prep_vggsound_train.py --shard 0 --max-clips 50     # quick test
"""
import argparse
import glob
import os
import re
import shutil
import tarfile
import tempfile
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from prep_vggsound import extract_audio, extract_frame, has_audio_stream   # same folder

NAME = re.compile(r"(.+)_(\d{6})\.mp4$")    # YouTube IDs can contain '_' and '-', so split on the last '_'
BATCH = 128                                  # clips held in memory at once


def load_split_table(csv_path):
    df = pd.read_csv(csv_path, header=None, names=["youtube_id", "start_time", "label_name", "split"],
                     dtype={"youtube_id": str})
    if not str(df.iloc[0]["start_time"]).strip().isdigit():          # file had a header row
        df = df.iloc[1:]
    df["start_time"] = df["start_time"].astype(int)
    df["split"] = df["split"].str.strip()
    return {(r.youtube_id, r.start_time): (r.label_name, r.split) for r in df.itertuples()}


def audiocaps_ids(manifest_dir):
    ids = set()
    for f in glob.glob(os.path.join(manifest_dir, "audiocaps_*.csv")):
        ids |= set(pd.read_csv(f, usecols=["youtube_id"], dtype=str)["youtube_id"])
    return ids


def process(job):
    """Worker: one clip. job = (clip_id, mp4 bytes, frame path, audio path)."""
    cid, data, jpg, wav = job
    tmp = Path(tempfile.mkdtemp(prefix="vggtr_", dir=os.environ.get("TMPDIR")))
    try:
        mp4 = tmp / "clip.mp4"
        mp4.write_bytes(data)
        ok_f, _ = extract_frame(mp4, Path(jpg))
        ok_a = has_audio_stream(mp4) and extract_audio(mp4, Path(wav))[0]
        if not (ok_f and ok_a):
            Path(jpg).unlink(missing_ok=True)
            Path(wav).unlink(missing_ok=True)
            return cid, False
        return cid, True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    raw = os.environ["DTG_RAW"]
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--split", default="train", choices=["train", "test"])
    p.add_argument("--tar", default=None, help="default: $DTG_RAW/vggsound/vggsound_XX.tar.gz")
    p.add_argument("--csv", default=os.path.join(raw, "vggsound", "vggsound.csv"))
    p.add_argument("--manifests", default=os.path.join(os.environ["DTG_DATA"], "manifests"))
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--max-clips", type=int, default=None, help="stop after this many kept clips")
    args = p.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} not found. Run: module load ffmpeg/7.1-7dmq")
    tar_path = args.tar or os.path.join(raw, "vggsound", f"vggsound_{args.shard:02d}.tar.gz")
    if not os.path.exists(tar_path):
        raise SystemExit(f"Shard not found: {tar_path}")

    table = load_split_table(args.csv)
    ac_ids = audiocaps_ids(args.manifests)
    print(f"vggsound.csv: {len(table)} clips; AudioCaps IDs to exclude: {len(ac_ids)}")

    out_root = Path(raw) / "vggsound" / f"{args.split}_extracted"
    (out_root / "frames").mkdir(parents=True, exist_ok=True)
    (out_root / "audio").mkdir(parents=True, exist_ok=True)
    Path(args.manifests).mkdir(parents=True, exist_ok=True)

    counts = {"seen": 0, "other_split": 0, "not_in_csv": 0, "in_audiocaps": 0, "failed": 0}
    rows, batch = [], []

    def flush(pool):
        for cid, ok in pool.map(process, [b[:4] for b in batch]):
            info = next(b[4] for b in batch if b[0] == cid)
            if ok:
                rows.append(info)
            else:
                counts["failed"] += 1
        batch.clear()

    with Pool(args.workers) as pool, tarfile.open(tar_path, "r|gz") as tar:
        for member in tar:                               # streams: the shard is never unpacked to disk
            m = NAME.search(member.name)
            if not member.isfile() or not m:
                continue
            counts["seen"] += 1
            ytid, start = m.group(1).split("/")[-1], int(m.group(2))
            meta = table.get((ytid, start))
            if meta is None:
                counts["not_in_csv"] += 1
                continue
            label, split = meta
            if split != args.split:
                counts["other_split"] += 1
                continue
            if ytid in ac_ids:
                counts["in_audiocaps"] += 1
                continue

            cid = f"{ytid}_{start}"
            jpg, wav = out_root / "frames" / f"{cid}.jpg", out_root / "audio" / f"{cid}.wav"
            info = {"id": cid, "youtube_id": ytid, "start_time": start, "image_path": str(jpg),
                    "audio_path": str(wav), "label_name": label, "caption": f"the sound of {label}",
                    "shard": args.shard}
            if jpg.exists() and wav.exists():
                rows.append(info)
            else:
                batch.append((cid, tar.extractfile(member).read(), str(jpg), str(wav), info))
                if len(batch) >= BATCH:
                    flush(pool)
                    print(f"  seen {counts['seen']}, kept {len(rows)}", flush=True)
            if args.max_clips and len(rows) + len(batch) >= args.max_clips:
                break
        if batch:
            flush(pool)

    df = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    out = Path(args.manifests) / f"vggsound_{args.split}_shard{args.shard:02d}.csv"
    df.to_csv(out, index=False)
    print(f"\nkept {len(df)} {args.split} clips -> {out}")
    print("skipped:", ", ".join(f"{k}={v}" for k, v in counts.items() if k != "seen"),
          f"(of {counts['seen']} clips in the shard read so far)")


if __name__ == "__main__":
    main()
