"""Content-based leakage check for the VGGSound test clips (they carry no YouTube IDs).

Compares each test clip's CLAP audio embedding with every AudioCaps train/val clip and drops
near-duplicates (cosine >= threshold, default from configs/default.yaml: eval.leakage_threshold).
Writes:
  $DTG_DATA/manifests/vggsound_test_leakage.csv   every clip's highest similarity, and whether it was kept
  $DTG_DATA/manifests/vggsound_test_eval_ids.txt  the clips every experiment evaluates on
E1 runs this automatically if the ids file is missing; run it by hand to change the threshold.

Usage:  python scripts/data/check_leakage.py [--threshold 0.95]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dtg.config import load_config          # noqa: E402
from dtg.leakage import build_eval_ids      # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--threshold", type=float)
    args = p.parse_args()
    cfg = load_config(args.config)
    threshold = args.threshold or cfg["eval"].get("leakage_threshold", 0.95)
    build_eval_ids(cfg, threshold)


if __name__ == "__main__":
    main()
