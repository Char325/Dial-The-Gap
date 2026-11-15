"""Load configs/default.yaml and resolve paths under $DTG_DATA."""
import os
from pathlib import Path

import numpy as np
import yaml


def load_config(path="configs/default.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    data = Path(os.environ["DTG_DATA"]).expanduser()
    cfg["data_root"] = str(data)
    cfg["manifests_dir"] = str(data / "manifests")
    cfg["features_dir"] = str(data / cfg.get("features_dir", "features"))
    cfg["runs_dir"] = str(data / cfg.get("runs_dir", "runs"))
    return cfg


def feature_path(cfg, encoder, dataset, modality):
    """e.g. features/clip_b32/coco_train.image.npz"""
    return Path(cfg["features_dir"]) / encoder / f"{dataset}.{modality}.npz"


def load_features(cfg, encoder, dataset, modality):
    """Returns (ids, feats). feats are raw (un-normalized) float32.
    For text, ids has one entry per caption (the item id it describes), so ids repeat."""
    z = np.load(feature_path(cfg, encoder, dataset, modality), allow_pickle=False)
    return z["ids"], z["feats"].astype(np.float32)

