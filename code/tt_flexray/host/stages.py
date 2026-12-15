"""Per-stage outputs of an upstream fxr UNet, named as reference/decompositions.py forward_plan names them."""
from collections import OrderedDict

import torch


def capture_stages(model, x: torch.Tensor) -> "OrderedDict[str, torch.Tensor]":
    stages, hooks = OrderedDict(), []
    for prefix, blocks in (("enc", model.down_blocks), ("dec", model.up_blocks)):
        for i, b in enumerate(blocks):
            hooks.append(b.register_forward_hook(lambda m, i_, o, k=f"{prefix}{i}": stages.__setitem__(k, o.clone())))
    try:
        stages["logits"] = model(x)
    finally:
        for h in hooks:
            h.remove()
    return stages
