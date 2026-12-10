"""Build COCO manifests for extract.py.

  images.csv    image_id, path               (one row per unique image)
  captions.csv  image_id, path, caption      (about 5 rows per image)

  python build_coco_manifest.py data/coco/annotations/captions_val2017.json \
      data/coco/val2017 data/coco
"""
import json
import os
import sys
import pandas as pd

ann_path, img_dir, out_dir = sys.argv[1:4]
ann = json.load(open(ann_path))

images = pd.DataFrame(
    [(im["id"], os.path.join(img_dir, im["file_name"])) for im in ann["images"]],
    columns=["image_id", "path"],
).sort_values("image_id")

captions = pd.DataFrame(
    [(a["image_id"], a["caption"].strip().replace("\n", " ")) for a in ann["annotations"]],
    columns=["image_id", "caption"],
).sort_values("image_id", kind="stable")

# attach each caption's image path so extract.py can run on captions.csv
# (map keeps the caption row order unchanged)
path_of = dict(zip(images["image_id"], images["path"]))
captions["path"] = captions["image_id"].map(path_of)
captions = captions[["image_id", "path", "caption"]]

missing = [p for p in images["path"] if not os.path.exists(p)]
print(f"{len(images)} images, {len(captions)} captions, {len(missing)} files missing")
assert not missing, "fix missing image files before extracting"
assert captions["path"].notna().all(), "some captions reference unknown image ids"

os.makedirs(out_dir, exist_ok=True)
images.to_csv(os.path.join(out_dir, "images.csv"), index=False)
captions.to_csv(os.path.join(out_dir, "captions.csv"), index=False)