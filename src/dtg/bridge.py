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


def fresh_datasets(cfg):
    """Names of the encoded VGGSound train shards (E5), e.g. ['vggsound_train_shard00', ...]."""
    import glob
    import os
    root = os.path.join(cfg["features_dir"], cfg["anchor"])
    names = {os.path.basename(f).split(".")[0] for f in glob.glob(os.path.join(root, "vggsound_train_shard*.*.npz"))}
    return sorted(names)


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

    def train_items(self, enc, seed):
        """Every training item of this encoder's modality, projected ("x"), plus caption links:
        "rows"/"text_item" pair each kept caption row of the anchor text with its item, and
        "first" is each item's first caption row by row order (-1 if it has none).
        Caption vectors themselves stay in anchor_text() so they are held in memory once."""
        def compute():
            m = modality_of(enc)
            item_ids, feats = load_features(self.cfg, enc, TRAIN[m], m)
            x = self.to_space(enc, seed, feats)
            text_ids, _ = self.anchor_text(TRAIN[m])
            index = {k: i for i, k in enumerate(item_ids)}
            rows = np.array([r for r, k in enumerate(text_ids) if k in index])
            text_item = np.array([index[text_ids[r]] for r in rows])
            first = np.full(len(x), -1)
            first[text_item[::-1]] = rows[::-1]          # assignment in reverse: the first row wins
            return {"ids": item_ids, "x": x, "rows": rows, "text_item": text_item, "first": first,
                    "dataset": TRAIN[m]}
        return self.get(("items", enc, seed), compute)

    def train(self, enc, seed):
        """Gap/residual on training pairs ("delta", "gap", "resid", "ratio"), the training mean
        ("mu", for C3) and a fixed subsample of training vectors ("bank", for CSLS)."""
        def compute():
            it = self.train_items(enc, seed)
            x = it["x"]
            z = self.anchor_text(it["dataset"])[1]
            st = gap_stats(x, z[it["rows"]], it["text_item"])
            st["mu"] = x.mean(0)
            rows = np.random.default_rng(0).choice(len(x), size=min(BANK_SIZE, len(x)), replace=False)
            st["bank"] = x[np.sort(rows)]            # same rows for every seed, so banks can be averaged
            return st
        return self.get(("train", enc, seed), compute)

    def dials(self, enc, seed):
        """E2b dial parameters (dtg.dials.fit) for one encoder and seed, from training data only."""
        from . import dials
        def compute():
            it = self.train_items(enc, seed)
            cap = self.get(("caption moments", it["dataset"]),
                           lambda: dials.moments(self.anchor_text(it["dataset"])[1], it["rows"]))
            return dials.fit(it["x"], cap, self.train(enc, seed)["delta"])
        return self.get(("dials", enc, seed), compute)

    def raw(self, enc, source):
        """Raw features of an evaluation source: 'vggsound_test', or 'fresh' (all VGGSound train shards, E5)."""
        def compute():
            m = modality_of(enc)
            if source != "fresh":
                return load_features(self.cfg, enc, source, m)
            parts = [load_features(self.cfg, enc, d, m) for d in fresh_datasets(self.cfg)]
            if not parts:
                raise SystemExit("No VGGSound train shards encoded yet (features/*/vggsound_train_shardXX.*.npz).")
            return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        return self.get(("raw", enc, source), compute)

    def test(self, enc, seed, ids, source="vggsound_test"):
        """Projected evaluation vectors, in the order of `ids` (seed None = native space)."""
        def compute():
            all_ids, feats = self.raw(enc, source)
            index = {k: i for i, k in enumerate(all_ids)}
            return self.to_space(enc, seed, feats[[index[k] for k in ids]])
        return self.get(("test", source, enc, seed, len(ids), ids[0], ids[-1]), compute)
