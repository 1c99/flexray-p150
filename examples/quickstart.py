"""Segment the shipped sample radiograph with the Python API and print the structures found.

    python examples/quickstart.py [--backend tt|cpu_fp32] [--profile fast|accurate] [--image path]
"""
import argparse
from pathlib import Path

from tt_flexray.api import FleXray

SAMPLE = Path(__file__).resolve().parents[1] / "code" / "tt_flexray" / "samples" / "chest_pa_cc0.jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend")
    ap.add_argument("--profile")
    ap.add_argument("--image", type=Path, default=SAMPLE)
    a = ap.parse_args()
    model = FleXray.from_pretrained(backend=a.backend, profile=a.profile)
    try:
        out = model(a.image.read_bytes())
    finally:
        model.close()
    found = {lab: int(out.masks[i].sum()) for i, lab in enumerate(out.labels) if out.masks[i].any()}
    print(model.info["backend"], model.info["profile"], f"{len(found)} labels present:", found)


if __name__ == "__main__":
    main()
