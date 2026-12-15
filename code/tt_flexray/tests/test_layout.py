import torch
import torch.nn.functional as F
from fxr.models import UNet

from tt_flexray.reference.decompositions import forward_plan
from tt_flexray.tt.layout import interp_matrix_align_corners, prepare_plan

FLEXRAY_KW = dict(convs_per_block=3, skip_connections=True, norm="instance", residual=True,
                  norm_after_activation=True, upsample_align_corners=True, residual_projection="auto",
                  residual_shortcut_norm=True)


def _randomize(model):
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    return model.eval()


def test_interp_matrix_matches_torch_bilinear_align_corners():
    for n in (4, 8, 128):
        x = torch.randn(1, 3, n, n, generator=torch.Generator().manual_seed(n))
        a = interp_matrix_align_corners(n, 2 * n)
        got = torch.einsum("ih,nchw,jw->ncij", a, x, a)
        ref = F.interpolate(x, size=(2 * n, 2 * n), mode="bilinear", align_corners=True)
        assert torch.allclose(got, ref, atol=1e-4), (n, (got - ref).abs().max())


def test_padded_plan_reproduces_upstream_unet_with_unaligned_channels():
    model = _randomize(UNet(1, 61, filters=(32, 48, 720), **FLEXRAY_KW))
    plan = prepare_plan(model)
    assert all(c % 32 == 0 for c in plan.padded_channels())
    x = torch.rand(1, 1, 32, 32, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = model(x)
        got = forward_plan(plan, x)["logits"]
    assert got.shape == ref.shape
    assert (got - ref).abs().max() <= 1e-4 * ref.abs().max().clamp(min=1), (got - ref).abs().max()


def test_plan_stage_names_follow_the_unet():
    model = _randomize(UNet(1, 5, filters=(32, 64, 96), **FLEXRAY_KW))
    plan = prepare_plan(model)
    with torch.no_grad():
        stages = forward_plan(plan, torch.rand(1, 1, 8, 8))
    assert list(stages) == ["enc0", "enc1", "enc2", "dec0", "dec1", "logits"]
    assert stages["enc2"].shape == (1, 96, 2, 2) and stages["dec1"].shape == (1, 32, 8, 8)


def test_captured_upstream_stages_match_the_plan_stages():
    from tt_flexray.host.stages import capture_stages
    model = _randomize(UNet(1, 7, filters=(32, 64, 96), **FLEXRAY_KW))
    x = torch.rand(1, 1, 32, 32, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        ref = capture_stages(model, x)
        got = forward_plan(prepare_plan(model), x)
    assert list(ref) == list(got)
    for k in ref:
        assert (ref[k] - got[k]).abs().max() <= 1e-4 * ref[k].abs().max().clamp(min=1), k


def test_negative_controls_change_the_host_output_and_leave_the_model_alone():
    from tt_flexray.tt.controls import CONTROLS, apply_control
    model = _randomize(UNet(1, 7, filters=(32, 64, 96), **FLEXRAY_KW))
    x = torch.rand(1, 1, 32, 32, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        ref = model(x)
        for name in CONTROLS:
            bad = forward_plan(prepare_plan(apply_control(model, name)), x)["logits"]
            assert (bad - ref).abs().max() > 0.1 * ref.abs().max(), name
        assert torch.equal(model(x), ref)
