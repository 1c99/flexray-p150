"""Negative controls: deliberate wiring bugs applied to a copy of an upstream member before prepare_plan.
Each must fail the frozen per-stage gates on the device (tests/test_gates.py, eval/stage_pcc/*__<control>.json).

- swap_skip: decoder concat order (skip, up) instead of (up, skip), via a column swap of the decoder input convs.
- flip_kernels: every 3x3 kernel rotated by 180 degrees (convolution instead of cross-correlation).
"""
import copy

import torch


def _swap_skip(model):
    skips = [b.layers[0].out_channels for b in model.down_blocks[:-1]][::-1]
    for blk, skip in zip(model.up_blocks, skips):
        convs = [blk.layers[0]] + ([blk.shortcut.conv] if not isinstance(blk.shortcut, torch.nn.Identity) else [])
        for conv in convs:
            up = conv.in_channels - skip
            w = conv.weight.data
            conv.weight.data = torch.cat((w[:, up:], w[:, :up]), dim=1)
    return model


def _flip_kernels(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d) and m.kernel_size == (3, 3):
            m.weight.data = m.weight.data.flip(-1, -2)
    return model


CONTROLS = {"swap_skip": _swap_skip, "flip_kernels": _flip_kernels}


def apply_control(model, name):
    return model if name is None else CONTROLS[name](copy.deepcopy(model))
