"""E5's fresh data: the VGGSound train-shard clips, split once into a holdout and a direct-pair pool.

Split rule (docs/E5_PREREGISTRATION.md): group clips by YouTube ID, shuffle the IDs with seed 0, and
fill the holdout with whole IDs until it holds HOLDOUT clean clips. A clip is clean if its CLAP audio
is below the leakage threshold (cosine 0.95) against every AudioCaps train and val clip, the same check
the VGGSound test set had. Everything not in the holdout is the direct-pair pool. Clips sharing a
YouTube ID therefore never sit on both sides.

The split is written once to $DTG_DATA/manifests/e5_holdout_ids.txt and e5_pool_ids.txt and then only
read, so it cannot change after results are seen.
"""
import glob
import os

import numpy as np
import pandas as pd

from .bridge import fresh_datasets
from .config import load_features
from .leakage import max_similarity

HOLDOUT, SPLIT_SEED = 3000, 0


def paths(cfg):
    m = cfg["manifests_dir"]
    return os.path.join(m, "e5_holdout_ids.txt"), os.path.join(m, "e5_pool_ids.txt")


def build(cfg, threshold=0.95, log=print):
    ho_path, pool_path = paths(cfg)
    shards = fresh_datasets(cfg)
    man = pd.concat([pd.read_csv(os.path.join(cfg["manifests_dir"], f"{d}.csv"), dtype={"youtube_id": str})
                     for d in shards], ignore_index=True)
    audio_enc = cfg["encoder_pairs"][next(iter(cfg["encoder_pairs"]))]["audio"]
    ids, feats = [], []
    for d in shards:
        i, f = load_features(cfg, audio_enc, d, "audio")
        ids.append(i)
        feats.append(f)
    ids, feats = np.concatenate(ids), np.concatenate(feats)
    ref = np.concatenate([load_features(cfg, audio_enc, d, "audio")[1] for d in ("audiocaps_train", "audiocaps_val")])
    sim = dict(zip(ids, max_similarity(feats, ref)))
    man = man[man["id"].isin(sim)]                       # clips that were actually encoded
    man["leak"] = man["id"].map(sim) >= threshold

    rng = np.random.default_rng(SPLIT_SEED)
    yt = np.array(sorted(man["youtube_id"].unique()))
    rng.shuffle(yt)
    clips_of = man.groupby("youtube_id")
    holdout, n_clean = [], 0
    for y in yt:
        if n_clean >= HOLDOUT:
            break
        g = clips_of.get_group(y)
        holdout += list(g.loc[~g.leak, "id"])
        n_clean += int((~g.leak).sum())
    hold_set = set(holdout)
    pool = sorted(man.loc[~man["id"].isin(hold_set), "id"])
    with open(ho_path, "w") as f:
        f.write("\n".join(sorted(holdout)) + "\n")
    with open(pool_path, "w") as f:
        f.write("\n".join(pool) + "\n")
    log(f"E5 split from {len(shards)} shard(s): {len(man)} clips, {int(man.leak.sum())} above the leakage "
        f"threshold; holdout {len(holdout)} clean clips, pool {len(pool)} clips -> {os.path.dirname(ho_path)}")


def load(cfg, which, log=print):
    """'holdout' or 'pool' ids (builds the split the first time)."""
    ho_path, pool_path = paths(cfg)
    if not os.path.exists(ho_path):
        build(cfg, log=log)
    with open(ho_path if which == "holdout" else pool_path) as f:
        return np.array([line.strip() for line in f if line.strip()])
