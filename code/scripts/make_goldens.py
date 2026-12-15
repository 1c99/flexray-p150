"""fp32 CPU goldens per sample: the upstream-preprocessed input, every stage of every member, member
probabilities, the ensemble probabilities and masks. Tensors go to goldens/tensors/ (not in git, > 5 MB);
goldens/MANIFEST.sha256 and <sample>.reference.json are committed.

python scripts/make_goldens.py [--members ...] [--samples chest_pa_cc0.jpg ...]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from tt_flexray import config
from tt_flexray.host.stages import capture_stages
from tt_flexray.reference.members import load_segmenter

CODE = Path(__file__).resolve().parents[1]
REPO = CODE.parent
SAMPLES = CODE / "tt_flexray" / "samples"
TENSORS = REPO / "goldens" / "tensors"


def _save(path: Path, t: torch.Tensor) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.ascontiguousarray(t.detach().float().numpy())
    np.save(path, a)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", default=list(config.MEMBERS))
    ap.add_argument("--samples", nargs="+", default=sorted(p.name for p in SAMPLES.glob("*.jpg")))
    a = ap.parse_args()
    torch.set_num_threads(4)
    seg = load_segmenter(a.members)
    manifest = {}
    for name in a.samples:
        stem = Path(name).stem
        x = seg.preprocess(SAMPLES / name)
        manifest[f"{stem}/input.npy"] = _save(TENSORS / stem / "input.npy", x)
        with torch.inference_mode():
            probs = []
            for member, model in zip(a.members, seg.models):
                for stage, t in capture_stages(model, x).items():
                    manifest[f"{stem}/{member}/{stage}.npy"] = _save(TENSORS / stem / member / f"{stage}.npy", t)
                    if stage == "logits":
                        probs.append(torch.sigmoid(t))
            pred = seg.predict(SAMPLES / name)
        mean = torch.stack(probs).mean(0)
        assert torch.allclose(pred.probabilities, mean, atol=1e-6), "segmenter output != mean of member sigmoids"
        manifest[f"{stem}/ensemble_probs.npy"] = _save(TENSORS / stem / "ensemble_probs.npy", mean)
        masks = pred.masks[0].bool()
        ref = {
            "sample": name, "sample_sha256": config.sha256(SAMPLES / name), "members": a.members,
            "weights": f"{config.WEIGHTS_REPO}@{config.WEIGHTS_REVISION}", "code": f"{config.CODE_REPO}@{config.CODE_COMMIT}",
            "backend": "cpu_fp32", "threshold": 0.5, "tta_samples": 1, "input_shape": list(x.shape),
            "input_sha256": manifest[f"{stem}/input.npy"],
            "pixels_per_label": {lab: int(masks[i].sum()) for i, lab in enumerate(seg.label_names)},
        }
        (SAMPLES / f"{stem}.reference.json").write_text(json.dumps(ref, indent=1) + "\n")
        print(stem, {k: v for k, v in ref["pixels_per_label"].items() if v})
    out = REPO / "goldens" / "MANIFEST.sha256"
    old = dict(l.split("  ")[::-1] for l in out.read_text().split("\n") if l) if out.exists() else {}
    old.update(manifest)
    out.write_text("".join(f"{h}  {k}\n" for k, h in sorted(old.items())))


if __name__ == "__main__":
    main()
