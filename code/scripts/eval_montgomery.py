"""Lung Dice of the fp32 CPU reference (5-member ensemble, upstream predict, threshold 0.5, no TTA) on the
Montgomery County CXR set (NLM; manual left and right lung masks). The set's terms ask not to redistribute
it, so images are fetched to a local cache outside the repo and only scores are committed.

The ground truth goes through the upstream geometry (pad to square, bilinear resize to 256 x 256) with no
intensity scaling, then > 0.5. FleXray `lungs` is compared with left | right.

python scripts/eval_montgomery.py [--n 20] [--cache DIR] [--out eval/montgomery_fp32_cpu.json]
"""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from fxr.inference.preprocessing import ImagePreprocessing
from PIL import Image

from tt_flexray import config
from tt_flexray.host.metrics import dice
from tt_flexray.reference.members import load_segmenter

BASE = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet"
REPO = Path(__file__).resolve().parents[2]


def _fetch(url: str, dst: Path):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
    return dst


def list_cases():
    html = urllib.request.urlopen(f"{BASE}/CXR_png/index.html", timeout=30).read().decode()
    import re
    return sorted(set(re.findall(r"MCUCXR_\d+_[01]\.png", html)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cache", type=Path, default=REPO.parent / "data" / "montgomery")
    ap.add_argument("--out", type=Path, default=REPO / "eval" / "montgomery_fp32_cpu.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    cases = list_cases()[:a.n]
    jobs = [(f"{BASE}/{sub}/{c}", a.cache / sub / c) for c in cases
            for sub in ("CXR_png", "ManualMask/leftMask", "ManualMask/rightMask")]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: _fetch(*j), jobs))
    seg = load_segmenter()
    lungs = seg.label_names.index("lungs")
    geom = ImagePreprocessing(image_size=seg.preprocessing.image_size, pad_to_square=True, scale="none")
    rows = []
    for c in cases:
        gt = (np.array(Image.open(a.cache / "ManualMask/leftMask" / c)) > 0) | \
             (np.array(Image.open(a.cache / "ManualMask/rightMask" / c)) > 0)
        gt256 = geom.prepare(gt.astype(np.float32))[0, 0] > 0.5
        with torch.inference_mode():
            pred = seg.predict(a.cache / "CXR_png" / c).masks[0, lungs].bool()
        rows.append({"case": c, "dice_lungs": dice(pred, gt256)})
        print(rows[-1], flush=True)
    d = np.array([r["dice_lungs"] for r in rows])
    res = {"dataset": "Montgomery County CXR set (NLM), first N cases in file-name order",
           "dataset_terms": "NLM readme: do not share outside the research group; images not redistributed",
           "backend": "cpu_fp32", "members": list(config.MEMBERS), "tta_samples": 1, "threshold": 0.5,
           "weights": f"{config.WEIGHTS_REPO}@{config.WEIGHTS_REVISION}", "n": len(rows),
           "dice_lungs_mean": float(d.mean()), "dice_lungs_median": float(np.median(d)),
           "dice_lungs_min": float(d.min()),
           "label_definition_note": "Montgomery masks exclude the lung behind the heart; FleXray lungs is the "
                                    "projected lung of a DRR-trained model, so the two definitions differ",
           "cases": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print({k: v for k, v in res.items() if k != "cases"})


if __name__ == "__main__":
    main()
