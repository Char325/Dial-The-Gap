"""Build Clotho manifests for extract.py.

  audio.csv     audio_id, path            (one row per unique clip)
  captions.csv  audio_id, path, caption   (5 rows per clip, same clip order)

Clotho's captions CSV has columns: file_name, caption_1 ... caption_5.

  python build_clotho_manifest.py clotho_captions_development.csv \
      data/clotho/development data/clotho
"""
import os
import sys
import pandas as pd

cap_csv, audio_dir, out_dir = sys.argv[1:4]
wide = pd.read_csv(cap_csv)
cap_cols = [c for c in wide.columns if c.startswith("caption_")]

audio = pd.DataFrame({
    "audio_id": wide["file_name"],
    "path": [os.path.join(audio_dir, f) for f in wide["file_name"]],
})

long = wide.melt(id_vars="file_name", value_vars=cap_cols,
                 var_name="variable", value_name="caption")
long = long.rename(columns={"file_name": "audio_id"})
long["caption"] = long["caption"].astype(str).str.strip().str.replace("\n", " ")

# keep clips in manifest order, captions 1..5 within each clip
order = {a: i for i, a in enumerate(audio["audio_id"])}
long = long.assign(_o=long["audio_id"].map(order)).sort_values(
    ["_o", "variable"], kind="stable")

# attach each caption's audio path so extract.py can run on captions.csv
path_of = dict(zip(audio["audio_id"], audio["path"]))
long["path"] = long["audio_id"].map(path_of)
long = long[["audio_id", "path", "caption"]]

missing = [p for p in audio["path"] if not os.path.exists(p)]
print(f"{len(audio)} clips, {len(long)} captions, {len(missing)} files missing")
assert not missing, "fix missing audio files before extracting"

os.makedirs(out_dir, exist_ok=True)
audio.to_csv(os.path.join(out_dir, "audio.csv"), index=False)
long.to_csv(os.path.join(out_dir, "captions.csv"), index=False)