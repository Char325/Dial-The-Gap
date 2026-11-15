"""Extract one frame + 48 kHz mono audio per VGGSound test clip (mteb/VGGSound parquet files).

For each clip:
  frame : JPEG of the frame at 5 s (or the middle, if the clip is shorter than 10 s)
  audio : 48 kHz mono WAV taken from the video's own sound track (44.1 kHz in the mp4),
          falling back to the 16 kHz `audio` column only if the video has no sound track.

Reads   $DTG_RAW/vggsound_mteb/data/test-*.parquet
Writes  $DTG_RAW/vggsound/test_extracted/{frames,audio}/<id>.{jpg,wav}
        $DTG_DATA/manifests/vggsound_test.csv
        columns: id, image_path, audio_path, label, label_name, caption, audio_source, parquet, row
        caption = "the sound of <label_name>"  (used as the shared text for E6)

Needs ffmpeg:  module load ffmpeg/7.1-7dmq
Resumable: clips whose frame and audio already exist are skipped.

Usage:  python scripts/data/prep_vggsound.py --workers 8
        python scripts/data/prep_vggsound.py --limit 20      # quick test on 20 clips
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import tempfile
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

FRAME_AT = 5.0      # seconds
SR = 48000


def run(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def duration(path):
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)])
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def has_audio_stream(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
             "-of", "csv=p=0", str(path)])
    return bool(r.stdout.strip())


def extract_frame(video, out_jpg):
    dur = duration(video)
    t = FRAME_AT if dur is None or dur >= 2 * FRAME_AT else dur / 2
    r = run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video),
             "-frames:v", "1", "-q:v", "2", str(out_jpg)])
    if not out_jpg.exists():            # seek failed (odd timestamps): take the first frame
        r = run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video),
                 "-frames:v", "1", "-q:v", "2", str(out_jpg)])
    return out_jpg.exists(), r.stderr.strip()


def extract_audio(src, out_wav):
    r = run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-vn",
             "-ac", "1", "-ar", str(SR), "-t", "10", "-c:a", "pcm_s16le", str(out_wav)])
    return out_wav.exists(), r.stderr.strip()


def process_file(job):
    """Worker: handle every row of one parquet file. Streams rows to keep memory low."""
    fidx, path, out_root, limit = job
    frames, audio = Path(out_root) / "frames", Path(out_root) / "audio"
    rows, errors = [], []
    tmp = Path(tempfile.mkdtemp(prefix="vgg_", dir=os.environ.get("TMPDIR")))
    try:
        row = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
            for rec in batch.to_pylist():
                if limit is not None and row >= limit:
                    break
                cid = f"vggtest_{fidx:03d}_{row:04d}"
                jpg, wav = frames / f"{cid}.jpg", audio / f"{cid}.wav"
                info = {"id": cid, "image_path": str(jpg), "audio_path": str(wav),
                        "label": rec["label"], "audio_source": "video", "parquet": path, "row": row}

                if not (jpg.exists() and wav.exists()):
                    mp4 = tmp / "clip.mp4"
                    mp4.write_bytes(rec["video"]["bytes"])
                    ok_f, err_f = extract_frame(mp4, jpg)
                    if has_audio_stream(mp4):
                        ok_a, err_a = extract_audio(mp4, wav)
                    else:
                        ok_a = False
                    if not ok_a and rec.get("audio") and rec["audio"].get("bytes"):
                        fallback = tmp / "fallback.wav"
                        fallback.write_bytes(rec["audio"]["bytes"])
                        ok_a, err_a = extract_audio(fallback, wav)
                        info["audio_source"] = "audio_column_16k"
                    if not (ok_f and ok_a):
                        errors.append(f"{cid}: frame_ok={ok_f} audio_ok={ok_a}")
                        jpg.unlink(missing_ok=True)
                        wav.unlink(missing_ok=True)
                        row += 1
                        continue
                rows.append(info)
                row += 1
            if limit is not None and row >= limit:
                break
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return rows, errors


def label_names(parquet_file):
    """ClassLabel names stored in the Hugging Face metadata of the parquet schema."""
    meta = pq.read_schema(parquet_file).metadata or {}
    info = json.loads(meta.get(b"huggingface", b"{}"))
    feat = info.get("info", {}).get("features", {}).get("label", {})
    return feat.get("names")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=os.path.join(os.environ["DTG_RAW"], "vggsound_mteb", "data"))
    p.add_argument("--extract", default=os.path.join(os.environ["DTG_RAW"], "vggsound", "test_extracted"))
    p.add_argument("--out", default=os.path.join(os.environ["DTG_DATA"], "manifests"))
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--limit", type=int, default=None, help="test mode: clips per parquet file, first file only")
    args = p.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} not found. Run: module load ffmpeg/7.1-7dmq")

    files = sorted(glob.glob(os.path.join(args.raw, "test-*.parquet")))
    if not files:
        raise SystemExit(f"No test-*.parquet files in {args.raw}")
    if args.limit is not None:
        files = files[:1]
    names = label_names(files[0])
    if names is None:
        print("WARNING: no label names in parquet metadata; label_name will be empty")

    out_root = Path(args.extract)
    (out_root / "frames").mkdir(parents=True, exist_ok=True)
    (out_root / "audio").mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    jobs = [(i, f, str(out_root), args.limit) for i, f in enumerate(files)]
    rows, errors = [], []
    with Pool(args.workers) as pool:
        for k, (r, e) in enumerate(pool.imap_unordered(process_file, jobs), 1):
            rows += r
            errors += e
            print(f"  {k}/{len(files)} files done, {len(rows)} clips so far, {len(errors)} failed", flush=True)

    df = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    df["label_name"] = df["label"].map(lambda l: names[l] if names else "")
    df["caption"] = df["label_name"].map(lambda n: f"the sound of {n}" if n else "")
    cols = ["id", "image_path", "audio_path", "label", "label_name", "caption", "audio_source", "parquet", "row"]
    name = "vggsound_test_sample.csv" if args.limit is not None else "vggsound_test.csv"
    df[cols].to_csv(out / name, index=False)

    print(f"\n{len(df)} clips -> {out / name}")
    print(f"audio from video track: {(df['audio_source'] == 'video').sum()}, "
          f"from 16 kHz column: {(df['audio_source'] != 'video').sum()}")
    if errors:
        (out / "vggsound_test_errors.txt").write_text("\n".join(errors) + "\n")
        print(f"{len(errors)} clips failed; listed in {out / 'vggsound_test_errors.txt'}")


if __name__ == "__main__":
    main()

