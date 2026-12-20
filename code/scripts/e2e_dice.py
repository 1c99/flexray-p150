"""Per-structure Dice of TT masks vs fp32 CPU masks on a sample, for an ensemble of members.

Cached mode (default) reads the device logits stage_pcc.py saved for each member and applies the upstream
post-processing (sigmoid, mean over members, threshold 0.5). Live mode (--live, on the device) runs the
upstream FleXraySegmenter from the raw image file with TTMember networks, so preprocessing, ensembling and
thresholding are upstream code end to end.

python scripts/e2e_dice.py --sample chest_pa_cc0 --profile accurate --members flux0375 ... [--live] [--control X]
    [--out-dir packaging/evidence/p150/wavefive-r7-9700x/e2e] [--logits-dir eval/scratch/p150_logits]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tt_flexray import config, runenv
from tt_flexray.host.metrics import per_label_dice
from tt_flexray.reference.members import load_segmenter
from tt_flexray._vendor.tt_med_common.unet.compare import metrics

REPO = Path(__file__).resolve().parents[2]
TENSORS = REPO / "goldens" / "tensors"
SAMPLES = REPO / "code" / "tt_flexray" / "samples"


def ensemble_probs(member_logits):
    """Upstream ensembling of per-member logits: sigmoid per member, then the mean over members."""
    return torch.stack([torch.sigmoid(torch.from_numpy(x)) for x in member_logits]).mean(0)


def summarize(got_probs, ref_probs, labels, threshold=0.5):
    got, ref = got_probs[0] >= threshold, ref_probs[0] >= threshold
    d = per_label_dice(got, ref, labels)
    fg = {k: v for k, v in d.items() if k != "background"}
    m = metrics(got_probs, ref_probs)
    return {"prob_pcc": m["pcc"], "prob_nrmse": m["nrmse"], "n_labels_fg": len(fg), "pixel_agreement": float((got == ref).float().mean()),
            "mean_dice_fg": float(np.mean(list(fg.values()))) if fg else 1.0,
            "min_dice_fg": float(min(fg.values())) if fg else 1.0,
            "min_dice_label": min(fg, key=fg.get) if fg else None,
            "max_abs_prob_diff": float((got_probs - ref_probs).abs().max()),
            "per_label_dice": d}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="chest_pa_cc0")
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--members", nargs="+", default=list(config.MEMBERS))
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--control")
    ap.add_argument("--out-dir", type=Path, help="result JSON directory (default eval/e2e)")
    ap.add_argument("--logits-dir", type=Path, help="cached mode: device logits root (default goldens/tensors)")
    a = ap.parse_args(argv)
    seg = load_segmenter(a.members)
    ref = ensemble_probs([np.load(TENSORS / a.sample / m / "logits.npy") for m in a.members])
    t0 = time.time()
    if a.live:
        import ttnn
        from tt_flexray.tt.member import TTMember
        from tt_flexray.tt.profiles import PROFILES
        device = ttnn.open_device(device_id=0, l1_small_size=32768)
        try:
            tt_seg = load_segmenter(a.members, models=[TTMember(device, m, PROFILES[a.profile]) for m in seg.models])
            got = tt_seg.predict(SAMPLES / f"{a.sample}.jpg").probabilities
        finally:
            ttnn.close_device(device)
    else:
        suffix = f"__{a.control}" if a.control else ""
        got = ensemble_probs([np.load((a.logits_dir or TENSORS) / a.sample / f"tt_{a.profile}" / f"{m}{suffix}_logits.npy")
                              for m in a.members])
    res = {"sample": a.sample, "profile": a.profile, "members": a.members, "mode": "live" if a.live else "cached",
           "control": a.control, "backend": runenv.backend_label(), "reference": "cpu_fp32, same members",
           **summarize(got, ref, seg.label_names),
           ("sim_wall_s" if runenv.on_simulator() else "wall_s"): round(time.time() - t0, 1)}
    tag = "__".join([a.sample, a.profile, f"{len(a.members)}members", res["mode"]] + ([a.control] if a.control else []))
    out = (a.out_dir or REPO / "eval" / "e2e") / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print({k: v for k, v in res.items() if k != "per_label_dice"})


if __name__ == "__main__":
    main()
