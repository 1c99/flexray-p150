"""Host fp32 spec of the device decomposition: the padded Plan, max pool as two half-maxima, bilinear x2 as the
two interpolation matrices. forward_plan must equal the upstream UNet (tests/test_layout.py); the TTNN network
runs the same sequence of ops (tt/network.py)."""
from collections import OrderedDict

import torch
import torch.nn.functional as F

from tt_flexray.tt.layout import Plan, device_input, interp_matrix_align_corners

LEAKY_SLOPE = 0.01


def _inorm(x, gb, eps):
    g, b = gb
    mean = x.mean(dim=(2, 3), keepdim=True)
    var = ((x - mean) ** 2).mean(dim=(2, 3), keepdim=True)
    return (x - mean) * torch.rsqrt(var + eps) * g.view(1, -1, 1, 1) + b.view(1, -1, 1, 1)


def _conv(x, wb):
    w, b = wb
    return F.conv2d(x, w, b, padding=(w.shape[-1] - 1) // 2)


def run_block(blk, x, eps):
    if blk.shortcut is None:
        res = x
    else:
        res = _inorm(_conv(x, blk.shortcut[0]), blk.shortcut[1], eps)
    y = x
    last = len(blk.convs) - 1
    for i, (cw, nw) in enumerate(zip(blk.convs, blk.norms)):
        y = _inorm(F.leaky_relu(_conv(y, cw), LEAKY_SLOPE), nw, eps)
        if i == last:
            y = y + res
    return y


def maxpool2(x):
    n, c, h, w = x.shape
    r = torch.maximum(x[:, :, 0::2], x[:, :, 1::2])
    return torch.maximum(r[..., 0::2], r[..., 1::2])


def upsample2x(x):
    n, c, h, w = x.shape
    a_h = interp_matrix_align_corners(h, 2 * h)
    a_w = interp_matrix_align_corners(w, 2 * w)
    return torch.einsum("ih,nchw,jw->ncij", a_h, x, a_w)


def forward_plan(plan: Plan, x: torch.Tensor) -> "OrderedDict[str, torch.Tensor]":
    """Stages enc0..encN, dec0..decM, logits, each sliced to its real channels."""
    stages = OrderedDict()
    y = device_input(x, plan.split_input)
    skips = []
    for i, blk in enumerate(plan.down):
        y = run_block(blk, y, plan.eps)
        stages[f"enc{i}"] = y[:, :blk.cout]
        if i < len(plan.down) - 1:
            skips.append(y)
            y = maxpool2(y)
    for i, (blk, skip) in enumerate(zip(plan.up, reversed(skips))):
        y = run_block(blk, torch.cat((upsample2x(y), skip), dim=1), plan.eps)
        stages[f"dec{i}"] = y[:, :blk.cout]
    stages["logits"] = _conv(y, plan.head)[:, :plan.out_channels]
    return stages
