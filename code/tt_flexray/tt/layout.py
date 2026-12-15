"""Device weight layout of the FleXray UNet, with no ttnn import so the host suite tests it.

prepare_plan turns an upstream fxr UNet into a Plan whose every channel count is a multiple of 32. A tensor on
the device is a concatenation of segments (real channels, then zero padding); a conv weight's input axis is
scattered into the segments of its input, its output axis is zero-padded, and so are gamma, beta and bias.
Padded channels therefore stay exactly zero through the whole network.

split_input: the 1-channel image goes to the device as two bf16 channels, hi = bf16(x) and lo = bf16(x - hi), and
the first block's input weights see both through a copied column, so conv(hi) + conv(lo) carries about 16
mantissa bits of the image instead of 8. Rounding the image alone to bf16 costs NRMSE 0.05 at enc0 of the
flagship on the chest sample (host emulation; ttsim without the split measured 0.052).
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch

ALIGN = 32
Param = Tuple[torch.Tensor, torch.Tensor]  # (weight, bias) or (gamma, beta)


def pad_to(c: int, unit: int = ALIGN) -> int:
    return -(-c // unit) * unit


def interp_matrix_align_corners(n_in: int, n_out: int) -> torch.Tensor:
    """[n_out, n_in] linear interpolation matrix of torch's bilinear resize with align_corners=True."""
    a = torch.zeros(n_out, n_in, dtype=torch.float64)
    if n_in == 1:
        a[:, 0] = 1
        return a.float()
    for i in range(n_out):
        src = i * (n_in - 1) / (n_out - 1)
        j0 = min(int(src), n_in - 2)
        f = src - j0
        a[i, j0] += 1 - f
        a[i, j0 + 1] += f
    return a.float()


@dataclass(frozen=True)
class Segments:
    """Channel layout of one activation: [(real, padded), ...] in concat order."""
    parts: Tuple[Tuple[int, int], ...]

    @staticmethod
    def of(*reals: int) -> "Segments":
        return Segments(tuple((r, pad_to(r)) for r in reals))

    @property
    def padded(self) -> int:
        return sum(p for _, p in self.parts)

    def scatter(self, w: torch.Tensor) -> torch.Tensor:
        """Weight [Cout, sum(real), ...] -> [Cout, padded, ...] with zero columns at the pad positions."""
        assert w.shape[1] == sum(r for r, _ in self.parts), (w.shape, self.parts)
        out = w.new_zeros((w.shape[0], self.padded) + tuple(w.shape[2:]))
        src = dst = 0
        for r, p in self.parts:
            out[:, dst:dst + r] = w[:, src:src + r]
            src, dst = src + r, dst + p
        return out


def _pad0(t: torch.Tensor, n: int) -> torch.Tensor:
    out = t.new_zeros((n,) + tuple(t.shape[1:]))
    out[:t.shape[0]] = t
    return out


def _conv(conv, segs: Segments, cout_pad: int) -> Param:
    w = _pad0(segs.scatter(conv.weight.detach().float()), cout_pad)
    return w, _pad0(conv.bias.detach().float(), cout_pad)


def _norm(norm, cout_pad: int) -> Param:
    return _pad0(norm.weight.detach().float(), cout_pad), _pad0(norm.bias.detach().float(), cout_pad)


@dataclass
class Block:
    cout: int
    cout_pad: int
    convs: List[Param] = field(default_factory=list)
    norms: List[Param] = field(default_factory=list)
    shortcut: Optional[Tuple[Param, Param]] = None   # (1x1 conv, norm); None = identity


@dataclass
class Plan:
    in_channels: int
    out_channels: int
    eps: float
    down: List[Block]
    up: List[Block]
    head: Param
    split_input: bool = False

    def padded_channels(self) -> List[int]:
        return [b.cout_pad for b in self.down + self.up] + [self.head[0].shape[0]]


def _block(cb, segs: Segments) -> Block:
    layers = list(cb.layers)
    convs = [m for m in layers if isinstance(m, torch.nn.Conv2d)]
    norms = [m for m in layers if isinstance(m, torch.nn.InstanceNorm2d)]
    acts = [type(m).__name__ for m in layers if not isinstance(m, (torch.nn.Conv2d, torch.nn.InstanceNorm2d))]
    assert cb.norm_after_activation and set(acts) == {"LeakyReLU"} and len(convs) == len(norms) == len(acts), acts
    assert all(m.negative_slope == 0.01 for m in layers if isinstance(m, torch.nn.LeakyReLU))
    cout = convs[0].out_channels
    blk = Block(cout=cout, cout_pad=pad_to(cout))
    s = segs
    for conv, norm in zip(convs, norms):
        blk.convs.append(_conv(conv, s, blk.cout_pad))
        blk.norms.append(_norm(norm, blk.cout_pad))
        s = Segments.of(cout)
    if isinstance(cb.shortcut, torch.nn.Identity):
        assert segs == Segments.of(cout), (segs, cout)
    else:
        sc = cb.shortcut
        blk.shortcut = (_conv(sc.conv, segs, blk.cout_pad), _norm(sc.instancenorm, blk.cout_pad))
    return blk


def _duplicate_input_column(wb: Param) -> Param:
    w, b = wb
    w = w.clone()
    w[:, 1] = w[:, 0]
    return w, b


def prepare_plan(model, split_input: bool = False) -> Plan:
    assert model.skip_connections and model.upsample_align_corners
    eps = {m.eps for m in model.modules() if isinstance(m, torch.nn.InstanceNorm2d)}
    assert len(eps) == 1, eps
    in_ch = model.down_blocks[0].layers[0].in_channels
    down, skips = [], []
    segs = Segments.of(in_ch)
    for cb in model.down_blocks:
        b = _block(cb, segs)
        down.append(b)
        skips.append(b.cout)
        segs = Segments.of(b.cout)
    up = []
    cur = down[-1].cout
    for cb, skip in zip(model.up_blocks, reversed(skips[:-1])):
        b = _block(cb, Segments.of(cur, skip))
        up.append(b)
        cur = b.cout
    if split_input:
        assert in_ch == 1 and down[0].shortcut is not None
        b0 = down[0]
        b0.convs[0] = _duplicate_input_column(b0.convs[0])
        b0.shortcut = (_duplicate_input_column(b0.shortcut[0]), b0.shortcut[1])
    head = model.output_conv
    out_pad = pad_to(head.out_channels)
    return Plan(in_channels=in_ch, out_channels=head.out_channels, eps=eps.pop(), down=down, up=up,
                head=_conv(head, Segments.of(cur), out_pad), split_input=split_input)


def device_input(x: torch.Tensor, split: bool) -> torch.Tensor:
    """[1, C, H, W] fp32 -> [1, pad32(C), H, W] fp32 holding exactly what the device receives before bf16
    rounding: x itself, or (hi, lo) when split."""
    if split:
        hi = x.float().bfloat16().float()
        x = torch.cat((hi, x.float() - hi), dim=1)
    return torch.nn.functional.pad(x.float(), (0, 0, 0, 0, 0, pad_to(x.shape[1]) - x.shape[1]))
