"""Which fidelity each conv of the TT UNet gets, on the host with a stand-in ttnn: enc0 (convs and shortcut) takes
`input_block_fidelity`, every other block `conv_fidelity`, the seg head `head_fidelity`."""
import importlib
import sys
from dataclasses import replace
from unittest import mock

import pytest

from tt_flexray.tt.layout import Block, Plan
from tt_flexray.tt.profiles import PROFILES

P = (None, None)


@pytest.fixture
def network(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", mock.MagicMock(name="ttnn"))
    for name in ("tt_flexray.tt.network", "tt_flexray.tt.ops", "tt_flexray.tt.fused_norm"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    net = importlib.import_module("tt_flexray.tt.network")
    convs = []

    class Conv:
        def __init__(self, device, w, b, fidelity, profile):
            self.fidelity = fidelity
            convs.append(self)

    monkeypatch.setattr(net.ops, "Conv", Conv)
    monkeypatch.setattr(net.ops, "Norm", lambda *a, **k: None)
    monkeypatch.setattr(net.ops, "Upsample2x", lambda *a, **k: None)
    yield net
    for name in ("tt_flexray.tt.network", "tt_flexray.tt.ops", "tt_flexray.tt.fused_norm"):
        sys.modules.pop(name, None)


def unet(net, profile):
    blk = lambda: Block(32, 32, convs=[P, P], norms=[P, P], shortcut=(P, P))  # noqa: E731
    plan = Plan(1, 61, 1e-5, down=[blk() for _ in range(3)], up=[blk() for _ in range(2)], head=P, split_input=True)
    return net.TTFlexrayUNet("device", plan, profile, hw=(16, 16))


def fidelities(b):
    return {c.fidelity for c in b.convs + [b.shortcut[0]]}


def test_enc0_convs_and_shortcut_take_the_input_block_fidelity(network):
    prof = replace(PROFILES["fast"], input_block_fidelity="IN", conv_fidelity="CONV", head_fidelity="HEAD")
    u = unet(network, prof)
    assert [fidelities(b) for b in u.down] == [{"IN"}, {"CONV"}, {"CONV"}]
    assert [fidelities(b) for b in u.up] == [{"CONV"}, {"CONV"}]
    assert u.head.fidelity == "HEAD"


def test_fast_runs_enc0_at_hifi4_and_the_rest_at_hifi2(network):
    """At HiFi2 in enc0, fast failed the held-out hand stage gates and flipped one toes pixel
    (packaging/evidence/p150/wavefive-r7-9700x/precision/)."""
    u = unet(network, PROFILES["fast"])
    assert [fidelities(b) for b in u.down] == [{"HiFi4"}, {"HiFi2"}, {"HiFi2"}]
    assert [fidelities(b) for b in u.up] == [{"HiFi2"}, {"HiFi2"}] and u.head.fidelity == "HiFi2"
