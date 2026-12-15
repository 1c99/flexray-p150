"""The member UNets of one ensemble as one metal trace on command queue 0: the input in one persistent device
buffer shared by every member, each member's `TTFlexrayUNet.forward_device`, the logits left on the device.

    ens = TracedEnsemble(nets)     # TTFlexrayUNet list; device opened with trace_region_size > 0, fast dispatch
    ens.capture(x)                 # needs the programs compiled and the conv weights prepared: run forward once first
    logits = ens.run(x)            # H2D into the input buffer, execute_trace, read each member's logits
    ens.close()

Trace capture needs fast dispatch (slow dispatch refuses record_begin). Between capture and the last replay no
device buffer is allocated except the readback, so every eager comparison runs before `capture`.

`replayed_members(ens)` gives the captured ensemble as the member modules upstream fxr calls one after another on
one batch, so `FleXraySegmenter.predict` (preprocessing, ensemble mean, threshold) runs unchanged over the trace.
"""
import importlib

import torch

DEFAULT_TRACE_REGION_SIZE = 1 << 30  # one member at 256 x 256 fits in it on a p150
CQ = 0


class TracedEnsemble:
    def __init__(self, nets, ttnn_mod=None):
        if len({n.plan.split_input for n in nets}) != 1:
            raise ValueError("members disagree on plan.split_input, so they cannot share one input buffer")
        self.nets = list(nets)
        self.device = self.nets[0].device
        self.ttnn = ttnn_mod or importlib.import_module("ttnn")
        self.input = self.outputs = self.trace_id = None
        self._closed = False

    def capture(self, x) -> None:
        if self.trace_id is not None or self._closed:
            raise RuntimeError("TracedEnsemble: already captured")
        tt = self.ttnn
        self.input = self.nets[0].upload(x)
        self.trace_id = tt.begin_trace_capture(self.device, cq_id=CQ)  # set first: close() releases a failed capture
        try:
            self.outputs = [n.forward_device(self.input) for n in self.nets]
        finally:
            tt.end_trace_capture(self.device, self.trace_id, cq_id=CQ)

    def replay(self, blocking: bool = False) -> None:
        if self.trace_id is None:
            raise RuntimeError("TracedEnsemble: not captured")
        self.ttnn.execute_trace(self.device, self.trace_id, cq_id=CQ, blocking=blocking)

    def run(self, x):
        """Per-member logits [1, out_channels, H, W] fp32 for this input, through the captured trace."""
        if self.trace_id is None:
            raise RuntimeError("TracedEnsemble: not captured")
        self.ttnn.copy_host_to_device_tensor(self.nets[0].host_input(x), self.input, cq_id=CQ)
        self.replay(blocking=True)
        return [n.logits_to_host(o) for n, o in zip(self.nets, self.outputs)]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.trace_id is not None:
            self.ttnn.release_trace(self.device, self.trace_id)
            self.trace_id = None


class TraceReplayError(RuntimeError):
    """A replay of a captured ensemble failed; the untraced members can still run."""


class _Replay:
    def __init__(self, ens: TracedEnsemble):
        self.ens, self.x, self.logits = ens, None, None

    def run(self, x):
        if x.shape[0] != 1:
            raise ValueError(f"the trace is captured for batch 1, got {tuple(x.shape)}")
        self.x, self.logits = None, None
        try:
            self.logits = self.ens.run(x.float())
        except Exception as e:  # noqa: BLE001 -- any replay failure hands the call to the untraced members
            raise TraceReplayError(f"trace replay failed: {type(e).__name__}: {e}") from e
        self.x = x


class _ReplayedMember(torch.nn.Module):
    def __init__(self, replay: _Replay, index: int):
        super().__init__()
        self.register_buffer("_host_device_marker", torch.zeros(1))   # fxr infers the member device from a buffer
        self.replay, self.index = replay, index

    def forward(self, x):
        if self.index == 0:
            self.replay.run(x)
        elif x is not self.replay.x:
            raise RuntimeError(f"replayed member {self.index} called on an input member 0 did not replay")
        return self.replay.logits[self.index]


def replayed_members(ens: TracedEnsemble):
    """One module per member: member 0 replays the trace on its input, the others return their logits of that
    replay. Upstream fxr calls them in member order on the same batch tensor."""
    replay = _Replay(ens)
    return [_ReplayedMember(replay, i) for i in range(len(ens.nets))]
