"""Download the pinned FleXray members (CC-BY-NC-4.0, research use only) and check every sha256.

python scripts/fetch_weights.py [--out DIR] [--members flux0375 ...]
"""
import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

from tt_flexray import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=config.weights_dir())
    ap.add_argument("--members", nargs="+", default=list(config.MEMBERS))
    a = ap.parse_args()
    hf_hub_download(config.WEIGHTS_REPO, "ensemble.json", revision=config.WEIGHTS_REVISION, local_dir=a.out)
    for m in a.members:
        for f in config.MEMBER_FILES:
            hf_hub_download(config.WEIGHTS_REPO, f"members/{m}/{f}", revision=config.WEIGHTS_REVISION, local_dir=a.out)
        config.member_dir(m, a.out)
        print(m, "ok")


if __name__ == "__main__":
    main()
