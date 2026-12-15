"""Count every op of one FleXray member at 256 x 256 (forward hooks on the upstream model) and write
eval/op_inventory.json.

python scripts/op_inventory.py
"""
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from tt_flexray import config
from tt_flexray.reference.members import load_member

REPO = Path(__file__).resolve().parents[2]


def main():
    model = load_member(config.FLAGSHIP)
    rows = defaultdict(lambda: {"count": 0, "gflop": 0.0, "shapes": set()})

    def hook(mod, inp, out):
        name = type(mod).__name__
        key = name
        flop = 0.0
        if isinstance(mod, torch.nn.Conv2d):
            key = f"Conv2d {mod.kernel_size[0]}x{mod.kernel_size[1]}"
            flop = 2 * out.numel() * mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
        r = rows[key]
        r["count"] += 1
        r["gflop"] += flop / 1e9
        r["shapes"].add(f"{tuple(inp[0].shape[1:])}->{tuple(out.shape[1:])}")

    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.InstanceNorm2d, torch.nn.LeakyReLU, torch.nn.MaxPool2d)):
            m.register_forward_hook(hook)
    calls = defaultdict(int)
    orig_interp, orig_cat = F.interpolate, torch.cat

    def interp(*a, **k):
        calls[f"interpolate {k.get('mode')} align_corners={k.get('align_corners')}"] += 1
        return orig_interp(*a, **k)

    def cat(*a, **k):
        calls["cat dim=1"] += 1
        return orig_cat(*a, **k)

    F.interpolate, torch.cat = interp, cat
    try:
        with torch.inference_mode():
            model(torch.rand(1, 1, 256, 256))
    finally:
        F.interpolate, torch.cat = orig_interp, orig_cat
    adds = sum(1 for b in list(model.down_blocks) + list(model.up_blocks) if b.shortcut is not None)
    out = {"member": config.FLAGSHIP, "input": [1, 1, 256, 256],
           "params": sum(p.numel() for p in model.parameters()),
           "modules": {k: {"count": v["count"], "gflop": round(v["gflop"], 3), "shapes": sorted(v["shapes"])}
                       for k, v in sorted(rows.items())},
           "functional": dict(calls), "residual_adds": adds,
           "total_gflop": round(sum(v["gflop"] for v in rows.values()), 3)}
    p = REPO / "eval" / "op_inventory.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "modules"}),
          {k: (v["count"], v["gflop"]) for k, v in out["modules"].items()})


if __name__ == "__main__":
    main()
