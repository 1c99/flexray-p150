"""One member on the device vs its fp32 goldens: PCC, NRMSE and finiteness per stage. Writes
eval/stage_pcc/<sample>__<member>__<profile>[__<control>].json and the device logits to
goldens/tensors/<sample>/tt_<profile>/<member>[__<control>]_logits.npy (for the end-to-end Dice).

python scripts/stage_pcc.py --member flux0375 --profile accurate --sample chest_pa_cc0 [--control swap_skip]
    [--out-dir packaging/evidence/p150/wavefive-r7-9700x/stage_pcc --logits-dir eval/scratch/p150_logits]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tt_flexray import config, runenv
from tt_flexray.reference.members import load_member
from tt_flexray.tt.controls import CONTROLS, apply_control
from tt_flexray._vendor.tt_med_common.unet.compare import metrics
from tt_flexray.tt.layout import prepare_plan

REPO = Path(__file__).resolve().parents[2]
TENSORS = REPO / "goldens" / "tensors"


def output_paths(sample, member, profile, control, out_dir=None, logits_root=None):
    """(result JSON, device logits .npy); defaults are the committed ttsim locations."""
    tag = "__".join([sample, member, profile] + ([control] if control else []))
    out = Path(out_dir or REPO / "eval" / "stage_pcc") / f"{tag}.json"
    logits = Path(logits_root or TENSORS) / sample / f"tt_{profile}" / f"{member}{'__' + control if control else ''}_logits.npy"
    return out, logits


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", default=config.FLAGSHIP, choices=config.MEMBERS)
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--sample", default="chest_pa_cc0")
    ap.add_argument("--control", choices=sorted(CONTROLS))
    ap.add_argument("--out-dir", type=Path, help="result JSON directory (default eval/stage_pcc)")
    ap.add_argument("--logits-dir", type=Path, help="device logits root (default goldens/tensors)")
    a = ap.parse_args(argv)
    import ttnn
    from tt_flexray.tt.network import TTFlexrayUNet
    from tt_flexray.tt.profiles import PROFILES

    x = torch.from_numpy(np.load(TENSORS / a.sample / "input.npy"))
    plan = prepare_plan(apply_control(load_member(a.member), a.control), PROFILES[a.profile].split_input)
    device = ttnn.open_device(device_id=0, l1_small_size=32768)
    try:
        t0 = time.time()
        net = TTFlexrayUNet(device, plan, PROFILES[a.profile], hw=tuple(x.shape[2:]))
        t1 = time.time()
        got = net.stages(x, log=lambda k: print(f"stage {k} done at {time.time() - t1:.0f} s", flush=True))
        t2 = time.time()
    finally:
        ttnn.close_device(device)
    out, out_logits = output_paths(a.sample, a.member, a.profile, a.control, a.out_dir, a.logits_dir)
    stages = {}
    for k, v in got.items():
        ref = torch.from_numpy(np.load(TENSORS / a.sample / a.member / f"{k}.npy"))
        m = metrics(v, ref) if torch.isfinite(v).all() else {"pcc": float("nan"), "nrmse": float("nan")}
        stages[k] = {**m, "finite": bool(torch.isfinite(v).all())}
        print(k, stages[k], flush=True)
    out_logits.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_logits, got["logits"].numpy())
    res = {"sample": a.sample, "member": a.member, "profile": a.profile, "control": a.control,
           "profile_table": PROFILES[a.profile].__dict__,
           "input_shape": list(x.shape), "backend": runenv.backend_label(), "stages": stages,
           ("sim_wall_s" if runenv.on_simulator() else "wall_s"): {"build": round(t1 - t0, 1), "forward": round(t2 - t1, 1)},
           "note": runenv.wall_label()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
