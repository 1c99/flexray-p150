"""The traced ensemble behind the Python API, on the host: the per-member modules upstream fxr calls, and the API's
choice between the traced and the untraced members. Fakes stand in for ttnn, the networks and the segmenter."""
import numpy as np
import pytest
import torch

from tt_flexray.api import FleXray
from tt_flexray.tests.fakes import FakeNet, FakeTtnn
from tt_flexray.tt.trace import TracedEnsemble, TraceReplayError, replayed_members


def captured(n=3):
    tt = FakeTtnn()
    nets = [FakeNet(tt, k + 1) for k in range(n)]
    ens = TracedEnsemble(nets, ttnn_mod=tt)
    ens.capture(torch.zeros(1, 1, 2, 2))
    return tt, nets, ens


def test_replayed_members_return_each_members_logits_from_one_replay():
    tt, nets, ens = captured()
    x = torch.arange(4.0).reshape(1, 1, 2, 2)
    got = [m(x) for m in replayed_members(ens)]
    assert [torch.equal(g, n.k * x + n.k) for g, n in zip(got, nets)] == [True] * 3
    assert sum(e[0] == "execute" for e in tt.log) == 1


def test_a_member_called_on_an_input_member_0_did_not_replay_is_refused():
    _, _, ens = captured()
    first, second, _ = replayed_members(ens)
    first(torch.ones(1, 1, 2, 2))
    with pytest.raises(RuntimeError, match="member 0"):
        second(torch.ones(1, 1, 2, 2))


def test_a_failed_replay_is_a_trace_replay_error():
    tt, _, ens = captured()

    def hung(*a, **k):
        raise RuntimeError("device timeout")

    tt.execute_trace = hung
    with pytest.raises(TraceReplayError, match="device timeout"):
        replayed_members(ens)[0](torch.ones(1, 1, 2, 2))


class _Pred:
    def __init__(self, p):
        self.probabilities = torch.full((1, 2, 4, 4), p)
        self.masks = (self.probabilities >= 0.5).to(torch.uint8)


class _Seg:
    label_names = ("background", "a")

    def __init__(self, p=None, error=None):
        self.p, self.error, self.calls = p, error, 0

    def predict(self, image, threshold=0.5):
        self.calls += 1
        if self.error:
            raise self.error
        return _Pred(self.p)


class _Ens:
    closed = False

    def close(self):
        self.closed = True


def _tt_model(traced_seg):
    m = FleXray(_Seg(0.25), "tt", "fast", ["flux0375"])
    ens = _Ens()
    m._use_trace(ens, traced_seg)
    return m, ens


def test_the_api_reports_the_traced_path_when_the_trace_runs():
    m, _ = _tt_model(_Seg(0.75))
    out = m(torch.zeros(1))
    assert out.execution == "traced" and m.info["execution"]["path"] == "traced"
    assert np.all(out.probabilities == 0.75) and out.to_dict()["execution"] == "traced"


def test_a_failed_replay_falls_back_to_the_untraced_members_for_good():
    traced = _Seg(error=TraceReplayError("replay failed: device timeout"))
    m, ens = _tt_model(traced)
    out = m(torch.zeros(1))
    assert out.execution == "untraced" and np.all(out.probabilities == 0.25)
    assert ens.closed and "device timeout" in m.info["execution"]["reason"]
    m(torch.zeros(1))
    assert traced.calls == 1


def test_an_input_error_inside_the_traced_call_is_raised_and_keeps_the_trace():
    m, ens = _tt_model(_Seg(error=ValueError("threshold")))
    with pytest.raises(ValueError):
        m(torch.zeros(1))
    assert not ens.closed and m.info["execution"]["path"] == "traced"


def test_the_cpu_backend_has_no_trace():
    m = FleXray(_Seg(0.25), "cpu_fp32", None, ["flux0375"])
    assert not m.capture_trace()
    assert m(torch.zeros(1)).execution == "untraced"
    assert m.info["execution"] == {"path": "untraced", "reason": "cpu_fp32 backend"}


def test_slow_dispatch_has_no_trace(monkeypatch):
    monkeypatch.setenv("TT_METAL_SLOW_DISPATCH_MODE", "1")
    m = FleXray(_Seg(0.25), "tt", "fast", ["flux0375"])
    assert not m.capture_trace()
    assert "slow dispatch" in m.info["execution"]["reason"]


def test_in_process_device_tests_run_after_the_one_that_opens_the_device_in_a_child():
    """A process keeps the p150 after close_device until it exits, so a child opened later waits forever."""
    from pathlib import Path
    files = sorted(p.name for p in Path(__file__).parent.glob("test_*_device.py"))
    assert files[0] == "test_e2e_device.py", files
