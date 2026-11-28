"""Content-based leakage check.

The mteb VGGSound test copy has no YouTube IDs, so a test clip that also appears in AudioCaps
(both come from YouTube) cannot be found by ID. Instead, compare audio content: a test clip whose
CLAP audio embedding is nearly identical to a training clip's is treated as the same recording
and dropped from evaluation.
"""
import numpy as np

from .heads import l2n


AUDIO_ENCODER = "laion_clap"
REFERENCE_SETS = ("audiocaps_train", "audiocaps_val")     # everything the audio head learned or was tuned on
THRESHOLDS = (0.90, 0.95, 0.98, 0.99)


def eval_ids_path(cfg):
    from pathlib import Path
    return Path(cfg["manifests_dir"]) / "vggsound_test_eval_ids.txt"


def build_eval_ids(cfg, threshold, log=print):
    """Score every VGGSound test clip against AudioCaps, write the report and the list of clips
    that pass, and return those ids."""
    import pandas as pd
    from .config import load_features
    ids, test = load_features(cfg, AUDIO_ENCODER, "vggsound_test", "audio")
    ref = np.concatenate([load_features(cfg, AUDIO_ENCODER, s, "audio")[1] for s in REFERENCE_SETS])
    best = max_similarity(test, ref)
    log(f"leakage check: {len(ids)} VGGSound test clips vs {len(ref)} AudioCaps clips (CLAP audio cosine)")
    for t in THRESHOLDS:
        log(f"    max similarity >= {t:.2f}: {(best >= t).sum()} clips")
    keep = best < threshold
    log(f"    dropping {(~keep).sum()} clips at threshold {threshold}; {keep.sum()} remain for evaluation")
    pd.DataFrame({"id": ids, "max_sim_to_audiocaps": best, "kept": keep}).to_csv(
        eval_ids_path(cfg).with_name("vggsound_test_leakage.csv"), index=False)
    kept = sorted(ids[keep].tolist())
    eval_ids_path(cfg).write_text("\n".join(kept) + "\n")
    return kept


def load_eval_ids(cfg, threshold, log=print):
    """The evaluation clip ids, building them on first use so every experiment shares one list."""
    p = eval_ids_path(cfg)
    if not p.exists():
        return build_eval_ids(cfg, threshold, log)
    return p.read_text().split()


N_DEV = 2000          # evaluation clips set aside for choosing between settings
SPLIT_SEED = 0        # fixed for the whole project


def split_paths(cfg):
    p = eval_ids_path(cfg)
    return {"dev": p.with_name("vggsound_test_dev_ids.txt"), "test": p.with_name("vggsound_test_final_ids.txt")}


def load_split(cfg, split, threshold, log=print):
    """Evaluation ids for one split.
    dev:  2,000 clips for choosing settings (tune and compare freely here)
    test: the rest, for the numbers reported in the paper (run once per final setting)
    all:  every clip that passed the leakage check
    The split is drawn once, with a fixed seed, and saved, so it never changes."""
    ids = load_eval_ids(cfg, threshold, log)
    if split == "all":
        return ids
    paths = split_paths(cfg)
    if not all(p.exists() for p in paths.values()):
        rng = np.random.default_rng(SPLIT_SEED)
        order = rng.permutation(len(ids))
        dev = sorted(ids[i] for i in order[:N_DEV])
        test = sorted(ids[i] for i in order[N_DEV:])
        paths["dev"].write_text("\n".join(dev) + "\n")
        paths["test"].write_text("\n".join(test) + "\n")
        log(f"split {len(ids)} evaluation clips into dev ({len(dev)}) and test ({len(test)})")
    return paths[split].read_text().split()


def max_similarity(test_feats, ref_feats, chunk=2048):
    """For each test vector, its highest cosine similarity to any reference vector."""
    T, R = l2n(test_feats.astype(np.float32)), l2n(ref_feats.astype(np.float32))
    best = np.full(len(T), -1.0, np.float32)
    for s in range(0, len(T), chunk):
        best[s:s + chunk] = (T[s:s + chunk] @ R.T).max(1)
    return best
