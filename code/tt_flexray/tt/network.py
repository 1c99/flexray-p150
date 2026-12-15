"""The FleXray UNet on the device: the op sequence of reference/decompositions.py forward_plan, run with TTNN."""
from collections import OrderedDict
from typing import Callable, Optional

import torch
import ttnn

from tt_flexray.tt import ops
from tt_flexray.tt.layout import Plan
from tt_flexray.tt.profiles import Profile


class TTBlock:
    def __init__(self, device, blk, eps: float, profile: Profile, fidelity: str):
        self.convs = [ops.Conv(device, w, b, fidelity, profile) for w, b in blk.convs]
        self.norms = [ops.Norm(device, g, b, eps, True, profile) for g, b in blk.norms]
        self.shortcut = None
        if blk.shortcut is not None:
            (w, b), (g, be) = blk.shortcut
            self.shortcut = (ops.Conv(device, w, b, fidelity, profile),
                             ops.Norm(device, g, be, eps, False, profile))

    def __call__(self, x):
        if self.shortcut is None:
            res = x
        else:
            c = self.shortcut[0](x)
            res = self.shortcut[1](c)
            ttnn.deallocate(c)
        y = x
        last = len(self.convs) - 1
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            c = conv(y)
            if y is not x:
                ttnn.deallocate(y)
            y = norm(c, residual=res if i == last else None)
            ttnn.deallocate(c)
        if self.shortcut is not None:
            ttnn.deallocate(res)
        return y


class TTFlexrayUNet:
    """One FleXray member. Built for one input size (H, W divisible by 2 ** (stages - 1))."""

    def __init__(self, device, plan: Plan, profile: Profile, hw=(256, 256)):
        assert plan.split_input == profile.split_input, (plan.split_input, profile.split_input)
        self.device, self.plan, self.profile, self.hw = device, plan, profile, tuple(hw)
        n_down = len(plan.down)
        assert hw[0] % 2 ** (n_down - 1) == 0 and hw[1] % 2 ** (n_down - 1) == 0, hw
        self.down = [TTBlock(device, b, plan.eps, profile,
                             profile.input_block_fidelity if i == 0 else profile.conv_fidelity)
                     for i, b in enumerate(plan.down)]
        self.up = [TTBlock(device, b, plan.eps, profile, profile.conv_fidelity) for b in plan.up]
        self.ups = []
        for i in range(len(plan.up)):
            s = 2 ** (n_down - 1 - i)
            self.ups.append(ops.Upsample2x(device, hw[0] // s, hw[1] // s, profile))
        w, b = plan.head
        self.head = ops.Conv(device, w, b, profile.head_fidelity, profile)

    def upload(self, x: torch.Tensor):
        """[1, C, H, W] fp32 host -> the device input tensor of forward_device."""
        assert x.shape[0] == 1 and tuple(x.shape[2:]) == self.hw, x.shape
        return ops.to_device(x, self.device, self.plan.split_input)

    def host_input(self, x: torch.Tensor):
        """The same tensor as upload(x), on the host, for copy_host_to_device_tensor into a persistent input."""
        assert x.shape[0] == 1 and tuple(x.shape[2:]) == self.hw, x.shape
        return ops.host_input(x, self.plan.split_input)

    def logits_to_host(self, logits) -> torch.Tensor:
        return ops.to_host(logits, self.plan.out_channels)

    def forward_device(self, inp, on_stage: Optional[Callable[[str, object, int], None]] = None):
        """Device input (upload) -> device logits. The input stays allocated, so a trace can replay on it."""
        y = inp
        skips = []
        for i, blk in enumerate(self.down):
            nxt = blk(y)
            if y is not inp:
                ttnn.deallocate(y)
            y = nxt
            if on_stage:
                on_stage(f"enc{i}", y, self.plan.down[i].cout)
            if i < len(self.down) - 1:
                skips.append(y)
                y = ops.maxpool2(y)
        for i, (blk, up, skip) in enumerate(zip(self.up, self.ups, reversed(skips))):
            u = up(y)
            ttnn.deallocate(y)
            cat = ops.concat_channels(u, skip)
            ttnn.deallocate(u)
            ttnn.deallocate(skip)
            y = blk(cat)
            ttnn.deallocate(cat)
            if on_stage:
                on_stage(f"dec{i}", y, self.plan.up[i].cout)
        logits = self.head(y)
        ttnn.deallocate(y)
        return logits

    def forward(self, x: torch.Tensor, on_stage: Optional[Callable[[str, object, int], None]] = None) -> torch.Tensor:
        """x [1, C, H, W] fp32 host -> logits [1, out_channels, H, W] fp32 host. on_stage(name, tensor, channels)
        sees every stage output while it is still on the device."""
        inp = self.upload(x)
        logits = self.forward_device(inp, on_stage)
        ttnn.deallocate(inp)
        out = self.logits_to_host(logits)
        ttnn.deallocate(logits)
        return out

    def stages(self, x: torch.Tensor, log=None) -> "OrderedDict[str, torch.Tensor]":
        got = OrderedDict()
        got["logits"] = None

        def keep(name, t, c):
            got[name] = ops.to_host(t, c)
            if log:
                log(name)
        out = self.forward(x, keep)
        got.move_to_end("logits")
        got["logits"] = out
        return got
