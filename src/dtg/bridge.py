"""Loading the bridge: trained heads, projected vectors, and training-pair statistics.

Shared by E1-E4 so every experiment projects and measures in exactly the same way.
seed=None means an encoder's own vectors with no head (only meaningful when that encoder is the
anchor, e.g. CLIP B/32 images already live in CLIP B/32's text space).
"""
from pathlib import Path

import numpy as np

from .config import load_features
from .encoders import MODELS
from .geometry import gap_stats
from .heads import Head, l2n, project

TRAIN = {"image": "coco_train", "audio": "audiocaps_train"}
BANK_SIZE = 20000      # training queries used to measure candidate popularity for CSLS
CSLS_K = 10


def modality_of(enc):
    return "image" if MODELS[enc][0] == "clip" else "audio"


def ensemble(arrays):
    return l2n(np.mean(arrays, axis=0))


class Store:
    """Loads and projects each thing once, however many experiments, pairs and methods share it."""

    def __init__(self, cfg):
        self.cfg, self.cache = cfg, {}

    def get(self, key, fn):
        if key not in self.cache:
            self.cache[key] = fn()
        return self.cache[key]

    def head(self, enc, seed):
        path = Path(self.cfg["runs_dir"]) / "heads" / f"{enc}_to_{self.cfg['anchor']}_seed{seed}.pt"
        if not path.exists():
            raise SystemExit(f"Missing head {path}. Run scripts/train_heads.py first.")
        return self.get(("head", enc, seed), lambda: Head.load(path)[0])

    def to_space(self, enc, seed, feats):
        return l2n(feats.astype(np.float32)) if seed is None else project(self.head(enc, seed), feats)

    def anchor_text(self, dataset):
        def load():
            ids, z = load_features(self.cfg, self.cfg["anchor"], dataset, "text")
            return ids, l2n(z)
        return self.get(("text", dataset), load)

    def train(self, enc, seed):
        """Gap/residual on training pairs ("delta", "gap", "resid", "ratio"), the training mean
        ("mu", for C3) and a fixed subsample of training vectors ("bank", for CSLS)."""
        def compute():
            m = modality_of(enc)
            item_ids, feats = load_features(self.cfg, enc, TRAIN[m], m)
            x = self.to_space(enc, seed, feats)
            text_ids, z = self.anchor_text(TRAIN[m])
            index = {k: i for i, k in enumerate(item_ids)}
            keep = np.array([k in index for k in text_ids])
            st = gap_stats(x, z[keep], np.array([index[k] for k in text_ids[keep]]))
            st["mu"] = x.mean(0)
            rows = np.random.default_rng(0).choice(len(x), size=min(BANK_SIZE, len(x)), replace=False)
            st["bank"] = x[np.sort(rows)]            # same rows for every seed, so banks can be averaged
            return st
        return self.get(("train", enc, seed), compute)

    def test(self, enc, seed, ids):
        """Projected VGGSound test vectors, in the order of `ids`."""
        def compute():
            m = modality_of(enc)
            all_ids, feats = load_features(self.cfg, enc, "vggsound_test", m)
            index = {k: i for i, k in enumerate(all_ids)}
            return self.to_space(enc, seed, feats[[index[k] for k in ids]])
        return self.get(("test", enc, seed, len(ids), ids[0], ids[-1]), compute)
