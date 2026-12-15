"""Compare the p150 device logits (eval/scratch/p150_logits) with the ttsim device logits (goldens/tensors/<sample>/
tt_<profile>) file by file and write packaging/evidence/p150/wavefive-r7-9700x/logits_vs_ttsim.json. Both trees are gitignored, so
this runs where both exist (the p150 host). Host only, no device.

python tools/p150_vs_ttsim.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
P150_LOGITS = REPO / "eval" / "scratch" / "p150_logits"
TTSIM_LOGITS = REPO / "goldens" / "tensors"
OUT = REPO / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x" / "logits_vs_ttsim.json"


def compare(p150_root=P150_LOGITS, ttsim_root=TTSIM_LOGITS):
    rows = []
    for f in sorted(p150_root.glob("*/tt_*/*_logits.npy")):
        rel = f.relative_to(p150_root)
        t = ttsim_root / rel
        a = np.load(f)
        row = {"file": str(rel), "p150_sha256": hashlib.sha256(a.tobytes()).hexdigest()}
        if t.is_file():
            b = np.load(t)
            row |= {"ttsim_sha256": hashlib.sha256(b.tobytes()).hexdigest(), "bitwise_equal": bool(np.array_equal(a, b)),
                    "max_abs_diff": float(np.abs(a.astype(np.float64) - b).max())}
        else:
            row |= {"ttsim_sha256": None, "bitwise_equal": None, "max_abs_diff": None}
        rows.append(row)
    both = [r for r in rows if r["bitwise_equal"] is not None]
    return {"compared": len(both), "bitwise_equal": sum(r["bitwise_equal"] for r in both),
            "p150_only": len(rows) - len(both), "rows": rows}


def live_input_vs_golden(samples=("chest_pa_cc0", "hand_pa_cc0")):
    """Max |input of the live upstream preprocessing on this host - goldens input.npy| per sample (CPU only)."""
    import sys
    import torch
    sys.path.insert(0, str(REPO / "code"))
    from tt_flexray.reference.members import load_segmenter
    seg = load_segmenter(["flux0375"])
    out = {}
    for s in samples:
        seen = []
        h = seg.models[0].register_forward_pre_hook(lambda m, a: seen.append(a[0].detach().clone()))
        with torch.inference_mode():
            seg.predict(REPO / "code" / "tt_flexray" / "samples" / f"{s}.jpg")
        h.remove()
        g = torch.from_numpy(np.load(TTSIM_LOGITS / s / "input.npy"))
        out[s] = float((seen[0][:1].float() - g).abs().max())
    return out


if __name__ == "__main__":
    res = compare()
    res["live_input_max_abs_diff_vs_golden"] = live_input_vs_golden()
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print({k: v for k, v in res.items() if k != "rows"})
