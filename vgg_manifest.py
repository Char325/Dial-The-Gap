"""Turn extracted VGGSound .mp4 clips into paired frame/audio manifests.

For each sampled clip: the middle frame (t=5 s) as .jpg and the first 10 s of
audio as 48 kHz mono .wav. Row i of frames.csv and audio.csv is the same clip.

  frames.csv  clip_id, label, path
  audio.csv   clip_id, label, path

  python build_vgg_manifest.py data/vggsound/vggsound.csv data/vggsound/clips \
      data/vggsound/out --n 3000 --per-class 10 --seed 0

Needs ffmpeg on PATH.
"""
import argparse
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("csv")
p.add_argument("clips_dir")
p.add_argument("out_dir")
p.add_argument("--n", type=int, default=3000, help="max clips overall")
p.add_argument("--per-class", type=int, default=10, help="max clips per class")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--workers", type=int, default=8)
a = p.parse_args()

if shutil.which("ffmpeg") is None:
    raise SystemExit("ffmpeg not found on PATH")

meta = pd.read_csv(a.csv, header=None, names=["youtube_id", "start_sec", "label", "split"])
meta["clip_id"] = meta["youtube_id"] + "_" + meta["start_sec"].astype(int).map("{:06d}".format)
label_of = dict(zip(meta["clip_id"], meta["label"]))

# clips actually on disk, matched to the CSV by filename stem
found = [(f.stem, str(f)) for f in Path(a.clips_dir).rglob("*.mp4") if f.stem in label_of]
df = pd.DataFrame(found, columns=["clip_id", "src"])
df["label"] = df["clip_id"].map(label_of)
print(f"{len(df)} clips on disk matched to the CSV, {df['label'].nunique()} classes")

# deterministic sample with a per-class cap
df = df.sample(frac=1, random_state=a.seed)
df = df.groupby("label", sort=False).head(a.per_class).head(a.n)
df = df.sort_values("clip_id").reset_index(drop=True)

fdir, adir = os.path.join(a.out_dir, "frames"), os.path.join(a.out_dir, "audio")
os.makedirs(fdir, exist_ok=True)
os.makedirs(adir, exist_ok=True)


def run(cmd):
    return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def process(row):
    fp = os.path.join(fdir, row.clip_id + ".jpg")
    ap = os.path.join(adir, row.clip_id + ".wav")
    ok_f = run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "5", "-i", row.src,
                "-frames:v", "1", "-q:v", "2", fp])
    ok_a = run(["ffmpeg", "-y", "-loglevel", "error", "-i", row.src,
                "-t", "10", "-vn", "-ac", "1", "-ar", "48000", ap])
    good = ok_f and ok_a and os.path.exists(fp) and os.path.exists(ap)
    if not good:
        for f in (fp, ap):
            if os.path.exists(f):
                os.remove(f)
        return None
    return (row.clip_id, row.label, fp, ap)


with ThreadPoolExecutor(a.workers) as ex:
    results = list(ex.map(process, df.itertuples()))
good = [r for r in results if r]
print(f"{len(good)} clips processed, {len(results) - len(good)} skipped (no audio/short/corrupt)")

out = pd.DataFrame(good, columns=["clip_id", "label", "frame_path", "audio_path"])
out[["clip_id", "label"]].assign(path=out["frame_path"]).to_csv(
    os.path.join(a.out_dir, "frames.csv"), index=False)
out[["clip_id", "label"]].assign(path=out["audio_path"]).to_csv(
    os.path.join(a.out_dir, "audio.csv"), index=False)
print(f"{out['label'].nunique()} classes in the final set")