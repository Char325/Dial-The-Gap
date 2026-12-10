"""Extract raw (unnormalized) CLIP / CLAP embeddings from a CSV manifest.

Manifest columns: `path` (image or audio file) and/or `caption` (text).

  python extract.py clip_image manifest.csv out.npy
  python extract.py clip_text  manifest.csv out.npy
  python extract.py clap_audio manifest.csv out.npy
  python extract.py clap_text  manifest.csv out.npy

For image/audio modes, each unique path is embedded once and the result is
expanded back to manifest row order, so a caption manifest (one row per
caption, repeated paths) yields rows aligned with the text embeddings.

Normalize later (gapkit.unit). CLIP features come out raw; CLAP's come out
already L2-normalized (the library does that), which is harmless.
Untested: check your transformers version if a processor argument errors
(e.g. ClapProcessor `audios=` vs `audio=`).
"""
import sys
import numpy as np
import pandas as pd
import torch

CLIP_ID = "openai/clip-vit-base-patch32"
CLAP_ID = "laion/clap-htsat-unfused"
BATCH = 64
CROP_SEC = 10.0  # audio: use only the first 10 s of every clip (train and test alike)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def batches(items, n=BATCH):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def feats(out):
    """Newer transformers return an output object whose .pooler_output holds the
    projected features; older versions return the tensor directly."""
    return out if torch.is_tensor(out) else out.pooler_output


def run(mode, items):
    out = []
    if mode.startswith("clip"):
        from transformers import CLIPModel, CLIPProcessor
        model = CLIPModel.from_pretrained(CLIP_ID).eval().to(dev)
        proc = CLIPProcessor.from_pretrained(CLIP_ID)
    else:
        from transformers import ClapModel, ClapProcessor
        model = ClapModel.from_pretrained(CLAP_ID).eval().to(dev)
        proc = ClapProcessor.from_pretrained(CLAP_ID)

    with torch.no_grad():
        for chunk in batches(items):
            if mode == "clip_image":
                from PIL import Image
                imgs = [Image.open(p).convert("RGB") for p in chunk]
                inp = proc(images=imgs, return_tensors="pt").to(dev)
                f = model.get_image_features(**inp)
            elif mode == "clip_text":
                inp = proc(text=chunk, return_tensors="pt", padding=True,
                           truncation=True).to(dev)
                f = model.get_text_features(**inp)
            elif mode == "clap_audio":
                import librosa
                wavs = [librosa.load(p, sr=48000, duration=CROP_SEC)[0]
                        for p in chunk]
                inp = proc(audio=wavs, sampling_rate=48000,
                           return_tensors="pt").to(dev)
                f = model.get_audio_features(**inp)
            else:  # clap_text
                inp = proc(text=chunk, return_tensors="pt", padding=True,
                           truncation=True).to(dev)
                f = model.get_text_features(**inp)
            out.append(feats(f).cpu().numpy())
            print(f"{sum(len(o) for o in out)}/{len(items)}", end="\r")
    return np.concatenate(out)


if __name__ == "__main__":
    mode, manifest, outpath = sys.argv[1:4]
    df = pd.read_csv(manifest)
    col = "caption" if mode.endswith("text") else "path"
    items = df[col].astype(str).tolist()
    if mode.endswith("text"):
        emb = run(mode, items)
    else:
        # embed each unique file once, then expand back to manifest row order
        codes, uniq = pd.factorize(pd.Series(items))
        emb = run(mode, list(uniq))[codes]
    np.save(outpath, emb)
    print(f"\nsaved {emb.shape} to {outpath}")