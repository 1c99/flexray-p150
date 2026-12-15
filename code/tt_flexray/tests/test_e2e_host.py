import pytest
import torch

from tt_flexray import config

pytestmark = pytest.mark.weights


class _BufferOnlyMember(torch.nn.Module):
    """Same shape as tt/member.py TTMember: no parameters, one buffer, a non-module network inside."""

    def __init__(self, upstream):
        super().__init__()
        self.register_buffer("_host_device_marker", torch.zeros(1))
        self.net = upstream.forward

    def forward(self, x):
        return torch.cat([self.net(x[i:i + 1]) for i in range(x.shape[0])])


def test_upstream_segmenter_drives_a_parameterless_member_with_identical_output():
    from tt_flexray.reference.members import load_segmenter
    seg = load_segmenter([config.FLAGSHIP])
    wrapped = load_segmenter([config.FLAGSHIP], models=[_BufferOnlyMember(seg.model)])
    sample = config.Path(__file__).resolve().parents[1] / "samples" / "hand_pa_cc0.jpg"
    with torch.inference_mode():
        a, b = seg.predict(sample), wrapped.predict(sample)
    assert torch.equal(a.masks, b.masks) and torch.allclose(a.probabilities, b.probabilities)


def test_summarize_reports_identity_as_perfect_and_a_flipped_mask_as_broken():
    import importlib.util
    spec = importlib.util.spec_from_file_location("e2e", config.Path(__file__).resolve().parents[2] / "scripts" / "e2e_dice.py")
    e2e = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e2e)
    p = torch.rand(1, 3, 32, 32)
    same = e2e.summarize(p, p.clone(), ["background", "a", "b"])
    assert same["mean_dice_fg"] == 1.0 and same["pixel_agreement"] == 1.0
    bad = e2e.summarize(1 - p, p, ["background", "a", "b"])
    assert bad["mean_dice_fg"] < 0.1


def test_summarize_scores_the_averaged_ensemble_probabilities():
    import importlib.util
    spec = importlib.util.spec_from_file_location("e2e", config.Path(__file__).resolve().parents[2] / "scripts" / "e2e_dice.py")
    e2e = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e2e)
    p = torch.rand(1, 3, 32, 32)
    same = e2e.summarize(p, p.clone(), ["background", "a", "b"])
    assert same["prob_pcc"] == 1.0 and same["prob_nrmse"] == 0.0 and same["n_labels_fg"] == 2
    bad = e2e.summarize(1 - p, p, ["background", "a", "b"])
    assert bad["prob_pcc"] < 0


class _FixedLogits(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.register_buffer("logits", logits)

    def forward(self, x):
        return self.logits.expand(x.shape[0], -1, -1, -1)


def test_ensemble_probs_matches_upstream_segmenter_averaging_over_members():
    import importlib.util
    from tt_flexray.reference.members import load_segmenter
    spec = importlib.util.spec_from_file_location("e2e", config.Path(__file__).resolve().parents[2] / "scripts" / "e2e_dice.py")
    e2e = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e2e)
    g = torch.Generator().manual_seed(0)
    logits = [4 * torch.randn(1, 61, 256, 256, generator=g) for _ in range(3)]
    seg = load_segmenter(list(config.MEMBERS)[:3], models=[_FixedLogits(x) for x in logits])
    sample = config.Path(__file__).resolve().parents[1] / "samples" / "hand_pa_cc0.jpg"
    with torch.inference_mode():
        upstream = seg.predict(sample).probabilities
    ours = e2e.ensemble_probs([x.numpy() for x in logits])
    assert ours.shape == upstream.shape
    torch.testing.assert_close(ours, upstream, rtol=0, atol=1e-6)
    assert not torch.allclose(ours, torch.sigmoid(torch.stack(logits).mean(0)), atol=1e-3)
