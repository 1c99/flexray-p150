"""Overlay of the shipped sample's masks, written to media/flexray_chest_overlay.png.

python scripts/make_demo.py [--backend cpu_fp32|tt] [--profile accurate]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from tt_flexray.api import FleXray

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "code" / "tt_flexray" / "samples" / "chest_pa_cc0.jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cpu_fp32")
    ap.add_argument("--profile")
    a = ap.parse_args()
    model = FleXray.from_pretrained(backend=a.backend, profile=a.profile)
    try:
        img = model.segmenter.preprocess(SAMPLE)[0, 0].numpy()
        out = model(SAMPLE.read_bytes())
    finally:
        model.close()
    base = np.repeat(((img - img.min()) / max(1e-6, np.ptp(img)) * 255)[..., None], 3, -1)
    rng = np.random.default_rng(0)
    colors = rng.integers(40, 255, (len(out.labels), 3))
    over = base.copy()
    for i in range(1, len(out.labels)):
        m = out.masks[i].astype(bool)
        over[m] = 0.5 * over[m] + 0.5 * colors[i]
    dst = ROOT / "media" / "flexray_chest_overlay.png"
    Image.fromarray(np.concatenate([base, over], 1).astype(np.uint8)).save(dst)
    print("wrote", dst, model.info["backend"], model.info["profile"])


if __name__ == "__main__":
    main()
