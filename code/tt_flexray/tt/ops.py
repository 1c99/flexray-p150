"""TTNN building blocks for the FleXray UNet, channels-last [1, 1, H, W, C] bf16 row-major in DRAM between ops.

Every channel count on the device is a multiple of 32: weights are zero-padded on both channel axes at
construction (720 -> 736, the 61-channel head -> 64), so padded channels stay exactly zero through conv,
LeakyReLU, InstanceNorm (gamma = beta = 0 there), residual add, pooling, upsampling and concat.

- Conv: ttnn.experimental.conv3d with D = 1 and kernel 1 along D (copied from totalsegmentator-p150 tt/ops.py).
- Norm: the fused InstanceNorm generic_op (tt/fused_norm.py), optionally preceded by LeakyReLU (FleXray runs
  conv -> LeakyReLU -> InstanceNorm) and followed by a residual add inside the kernel.
- maxpool2: 2x2 stride 2 as reshape + slice + maximum, exact in bf16.
- Upsample2x: bilinear, align_corners=True, as A_w along W then A_h along H with the exact interpolation matrices.
"""
from typing import Optional

import torch
import ttnn

from tt_flexray.tt.blocking import ALIGN, conv3d_blocking
from tt_flexray.tt.fused_norm import fused_instance_norm
from tt_flexray.tt.layout import device_input, interp_matrix_align_corners
from tt_flexray.tt.profiles import Profile

DTYPES = {"bfloat16": ttnn.bfloat16, "float32": ttnn.float32}
LEAKY_SLOPE = 0.01
DRAM = ttnn.DRAM_MEMORY_CONFIG


def kernel_config(device, fidelity: str, fp32_dest_acc: bool):
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=getattr(ttnn.MathFidelity, fidelity), math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc, packer_l1_acc=False)


class Conv:
    """2D conv as conv3d. weight [Cout, Cin, kh, kw] is already padded so Cout and Cin are multiples of 32."""

    def __init__(self, device, weight: torch.Tensor, bias: Optional[torch.Tensor], fidelity: str, profile: Profile):
        cout, cin, kh, kw = weight.shape
        assert cout % ALIGN == 0 and cin % ALIGN == 0, weight.shape
        self.device, self.cout, self.cin = device, cout, cin
        self.kernel, self.padding = (1, kh, kw), (0, (kh - 1) // 2, (kw - 1) // 2)
        self._w_host = weight.float().unsqueeze(2).contiguous()
        self.bias = None if bias is None else ttnn.from_torch(
            bias.float().reshape(1, -1), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        self.kcfg = kernel_config(device, fidelity, profile.fp32_dest_acc)
        self._prepared = {}

    def _config(self, out_dhw):
        cin_b, cout_b, t_b, h_b, w_b = conv3d_blocking(self.cin, self.cout, self.kernel, out_dhw)
        if cin_b not in self._prepared:
            self._prepared[cin_b] = ttnn.experimental.prepare_conv3d_weights(
                weight_tensor=ttnn.from_torch(self._w_host, dtype=ttnn.bfloat16), groups=1, C_in_block=cin_b,
                alignment=ALIGN, device=self.device)
        cfg = ttnn.Conv3dConfig(weights_dtype=ttnn.bfloat16, output_layout=ttnn.ROW_MAJOR_LAYOUT,
                                T_out_block=t_b, H_out_block=h_b, W_out_block=w_b, C_in_block=cin_b,
                                C_out_block=cout_b,
                                compute_with_storage_grid_size=self.device.compute_with_storage_grid_size())
        return self._prepared[cin_b], cfg

    def __call__(self, x):
        n, d, h, w, c = x.shape
        assert c == self.cin, f"conv expects {self.cin} input channels, got {c}"
        weight, cfg = self._config((d, h, w))
        return ttnn.experimental.conv3d(
            input_tensor=x, weight_tensor=weight, device=self.device, bias_tensor=self.bias, dtype=ttnn.bfloat16,
            output_channels=self.cout, kernel_size=self.kernel, stride=(1, 1, 1), padding=self.padding,
            config=cfg, compute_kernel_config=self.kcfg, memory_config=DRAM)


def _rows(x):
    n, d, h, w, c = x.shape
    assert n == 1 and d == 1, "batch 1 only"
    return ttnn.to_layout(ttnn.reshape(x, (1, 1, h * w, c)), ttnn.TILE_LAYOUT, memory_config=DRAM)


class Norm:
    """y = InstanceNorm(leaky(x) if pre_leaky else x) * gamma + beta (+ residual), gamma/beta padded with zeros."""

    def __init__(self, device, gamma: torch.Tensor, beta: torch.Tensor, eps: float, pre_leaky: bool,
                 profile: Profile):
        dtype = DTYPES[profile.norm_dtype]
        c = gamma.numel()
        self.gamma = ttnn.from_torch(gamma.float().reshape(1, 1, 1, c), device=device, dtype=dtype,
                                     layout=ttnn.TILE_LAYOUT)
        self.beta = ttnn.from_torch(beta.float().reshape(1, 1, 1, c), device=device, dtype=dtype,
                                    layout=ttnn.TILE_LAYOUT)
        self.eps, self.pre_leaky = eps, pre_leaky

    def __call__(self, x, residual=None):
        shape = tuple(x.shape)
        t = _rows(x)
        if self.pre_leaky:
            a = ttnn.leaky_relu(t, negative_slope=LEAKY_SLOPE, memory_config=DRAM)
            ttnn.deallocate(t)
            t = a
        r = None if residual is None else _rows(residual)
        y = fused_instance_norm(t, self.gamma, self.beta, self.eps, None, r)
        ttnn.deallocate(t)
        if r is not None:
            ttnn.deallocate(r)
        out = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        ttnn.deallocate(y)
        return ttnn.reshape(out, shape)


def _max_halves(t, rows: int, width: int):
    """[1, 1, rows, 2 * width] row-major -> elementwise max of its two column halves, [1, 1, rows, width] TILE."""
    a = ttnn.slice(t, [0, 0, 0, 0], [1, 1, rows, width])
    b = ttnn.slice(t, [0, 0, 0, width], [1, 1, rows, 2 * width])
    a_t = ttnn.to_layout(a, ttnn.TILE_LAYOUT, memory_config=DRAM)
    b_t = ttnn.to_layout(b, ttnn.TILE_LAYOUT, memory_config=DRAM)
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    m = ttnn.maximum(a_t, b_t, memory_config=DRAM)
    ttnn.deallocate(a_t)
    ttnn.deallocate(b_t)
    out = ttnn.to_layout(m, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
    ttnn.deallocate(m)
    return out


def maxpool2(x):
    """MaxPool2d(2, 2) on [1, 1, H, W, C] row-major (H, W even)."""
    n, d, h, w, c = x.shape
    assert h % 2 == 0 and w % 2 == 0, (h, w)
    rows = _max_halves(ttnn.reshape(x, (1, 1, h // 2, 2 * w * c)), h // 2, w * c)
    cols = _max_halves(ttnn.reshape(rows, (1, 1, (h // 2) * (w // 2), 2 * c)), (h // 2) * (w // 2), c)
    ttnn.deallocate(rows)
    return ttnn.reshape(cols, (1, 1, h // 2, w // 2, c))


class Upsample2x:
    """Bilinear x2, align_corners=True, for one input size (h, w)."""

    def __init__(self, device, h: int, w: int, profile: Profile):
        dt = DTYPES[profile.upsample_dtype]
        self.h, self.w, self.dtype = h, w, dt
        a_h = interp_matrix_align_corners(h, 2 * h)
        a_w_t = interp_matrix_align_corners(w, 2 * w).t().contiguous()
        self.a_h = ttnn.from_torch(a_h.reshape(1, 1, 2 * h, h), device=device, dtype=dt, layout=ttnn.TILE_LAYOUT)
        self.a_w_t = ttnn.from_torch(a_w_t.reshape(1, 1, w, 2 * w), device=device, dtype=dt, layout=ttnn.TILE_LAYOUT)
        self.kcfg = kernel_config(device, profile.upsample_fidelity, profile.fp32_dest_acc)

    def __call__(self, x):
        n, d, h, w, c = x.shape
        assert (h, w) == (self.h, self.w), ((h, w), (self.h, self.w))
        t = ttnn.to_layout(ttnn.reshape(x, (1, h, w, c)), ttnn.TILE_LAYOUT, memory_config=DRAM)
        if self.dtype != ttnn.bfloat16:
            t = ttnn.typecast(t, self.dtype)
        tw = ttnn.transpose(t, -2, -1, memory_config=DRAM)                 # [1, h, c, w]
        ttnn.deallocate(t)
        yw = ttnn.matmul(tw, self.a_w_t, memory_config=DRAM, compute_kernel_config=self.kcfg)   # [1, h, c, 2w]
        ttnn.deallocate(tw)
        y = ttnn.transpose(yw, -2, -1, memory_config=DRAM)                 # [1, h, 2w, c]
        ttnn.deallocate(yw)
        y = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        y = ttnn.to_layout(ttnn.reshape(y, (1, 1, h, 2 * w * c)), ttnn.TILE_LAYOUT, memory_config=DRAM)
        z = ttnn.matmul(self.a_h, y, memory_config=DRAM, compute_kernel_config=self.kcfg)        # [1, 1, 2h, 2wc]
        ttnn.deallocate(y)
        if self.dtype != ttnn.bfloat16:
            z = ttnn.typecast(z, ttnn.bfloat16)
        z = ttnn.to_layout(z, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        return ttnn.reshape(z, (1, 1, 2 * h, 2 * w, c))


def concat_channels(a, b):
    return ttnn.concat([a, b], dim=4, memory_config=DRAM)


def add(a, b):
    return ttnn.add(a, b, memory_config=DRAM)


def _channels_last(x_nchw: torch.Tensor, split: bool) -> torch.Tensor:
    return device_input(x_nchw, split).unsqueeze(2).permute(0, 2, 3, 4, 1).contiguous()


def to_device(x_nchw: torch.Tensor, device, split: bool = False):
    """[1, C, H, W] fp32 host -> [1, 1, H, W, pad32(C)] bf16 row-major in DRAM (layout.device_input)."""
    return ttnn.from_torch(_channels_last(x_nchw, split), device=device, dtype=ttnn.bfloat16,
                           layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)


def host_input(x_nchw: torch.Tensor, split: bool = False):
    """to_device's tensor on the host (for copy_host_to_device_tensor)."""
    return ttnn.from_torch(_channels_last(x_nchw, split), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)


def to_host(x, channels: int) -> torch.Tensor:
    """[1, 1, H, W, C'] device -> [1, channels, H, W] fp32."""
    return ttnn.to_torch(x).float()[..., :channels].permute(0, 4, 1, 2, 3)[:, :, 0].contiguous()
