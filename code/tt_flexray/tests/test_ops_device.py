"""Each device op vs its fp32 host spec on reduced shapes, both profiles. Gates here are op-level and loose
enough for bf16 activations; the frozen per-stage gates live in gates.json."""
import pytest
import torch
import torch.nn.functional as F

ttnn = pytest.importorskip("ttnn")
pytestmark = pytest.mark.device

from fxr.models import UNet  # noqa: E402

from tt_flexray.reference import decompositions as dec  # noqa: E402
from tt_flexray.tt import ops  # noqa: E402
from tt_flexray._vendor.tt_med_common.unet.compare import metrics  # noqa: E402
from tt_flexray.tt.layout import prepare_plan  # noqa: E402
from tt_flexray.tt.network import TTFlexrayUNet  # noqa: E402
from tt_flexray.tt.profiles import PROFILES  # noqa: E402

OP_PCC, OP_NRMSE = 0.999, 0.02


@pytest.fixture(scope="module")
def device():
    d = ttnn.open_device(device_id=0, l1_small_size=32768)
    yield d
    ttnn.close_device(d)


def _ok(got, ref, pcc=OP_PCC, nrmse=OP_NRMSE):
    assert torch.isfinite(got).all(), "non-finite device output"
    m = metrics(got, ref)
    print(m)
    assert m["pcc"] >= pcc and m["nrmse"] <= nrmse, m
    return m


def _nchw(c, h, w, seed=0):
    return torch.randn(1, c, h, w, generator=torch.Generator().manual_seed(seed))


def test_maxpool_is_exact_in_bf16(device):
    x = _nchw(64, 16, 16).bfloat16().float()
    got = ops.to_host(ops.maxpool2(ops.to_device(x, device)), 64)
    assert torch.equal(got, dec.maxpool2(x))


@pytest.mark.parametrize("profile", ["fast", "accurate"])
@pytest.mark.parametrize("hw,c", [((4, 4), 1024), ((16, 16), 96)])
def test_upsample_align_corners(device, profile, hw, c):
    x = _nchw(c, *hw).bfloat16().float()
    up = ops.Upsample2x(device, hw[0], hw[1], PROFILES[profile])
    got = ops.to_host(up(ops.to_device(x, device)), c)
    ref = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
    _ok(got, ref, pcc=0.9999, nrmse=0.012 if profile == "fast" else 0.005)


@pytest.mark.parametrize("profile", ["fast", "accurate"])
def test_conv_leaky_norm_residual(device, profile):
    p = PROFILES[profile]
    x = _nchw(64, 16, 16).bfloat16().float()
    w, b = torch.randn(64, 64, 3, 3) * 0.05, torch.randn(64) * 0.1
    g, be = 1 + 0.1 * torch.randn(64), 0.1 * torch.randn(64)
    res = _nchw(64, 16, 16, seed=1).bfloat16().float()
    conv, norm = ops.Conv(device, w, b, p.conv_fidelity, p), ops.Norm(device, g, be, 1e-5, True, p)
    xd = ops.to_device(x, device)
    got = ops.to_host(norm(conv(xd), residual=ops.to_device(res, device)), 64)
    ref = dec._inorm(F.leaky_relu(F.conv2d(x, w, b, padding=1), 0.01), (g, be), 1e-5) + res
    _ok(got, ref)


@pytest.mark.parametrize("profile", ["fast", "accurate"])
def test_reduced_unet_with_unaligned_channels(device, profile):
    torch.manual_seed(0)
    model = UNet(1, 61, filters=(32, 64, 720), convs_per_block=3, norm="instance", residual=True,
                 norm_after_activation=True, upsample_align_corners=True, residual_shortcut_norm=True).eval()
    plan = prepare_plan(model, PROFILES[profile].split_input)
    x = torch.rand(1, 1, 32, 32)
    with torch.no_grad():
        ref = dec.forward_plan(plan, x)
        assert torch.allclose(ref["logits"], model(x), atol=1e-4)
    got = TTFlexrayUNet(device, plan, PROFILES[profile], hw=(32, 32)).stages(x)
    assert list(got) == list(ref)
    for k in ref:
        print(k, end=" ")
        _ok(got[k], ref[k], pcc=0.995, nrmse=0.1)
