"""ttnn and member-network stand-ins for the host tests of the traced ensemble: no device, no weights."""
import torch


class FakeTensor:
    def __init__(self, value, on_device):
        self.value, self.on_device, self.alive = value.clone(), on_device, True


class FakeTtnn:
    """Ops run eagerly; between begin/end_trace_capture they are recorded instead, and execute_trace replays them."""

    def __init__(self):
        self.log, self.traces, self.recording, self.next_id = [], {}, None, 7

    def op(self, fn, *inputs):
        out = FakeTensor(torch.zeros(1), True)

        def run():
            assert all(t.alive for t in inputs), "a trace input was deallocated"
            out.value = fn(*[t.value for t in inputs])

        if self.recording is not None:
            self.traces[self.recording].append(run)
        else:
            run()
        return out

    def from_torch(self, t, device=None):
        self.log.append(("from_torch", device is not None))
        return FakeTensor(t, device is not None)

    def to_torch(self, t):
        assert self.recording is None, "read back inside a capture"
        return t.value.clone()

    def copy_host_to_device_tensor(self, host, dev, cq_id=0):
        assert not host.on_device and dev.on_device and dev.alive
        self.log.append(("h2d", cq_id))
        dev.value = host.value.clone()

    def deallocate(self, t):
        t.alive = False

    def begin_trace_capture(self, device, cq_id=0):
        self.log.append(("begin", cq_id))
        tid, self.next_id = self.next_id, self.next_id + 1
        self.traces[tid], self.recording = [], tid
        return tid

    def end_trace_capture(self, device, tid, cq_id=0):
        self.log.append(("end", cq_id))
        self.recording = None

    def execute_trace(self, device, tid, cq_id=0, blocking=True):
        self.log.append(("execute", cq_id, blocking))
        for run in self.traces[tid]:
            run()

    def synchronize_device(self, device):
        self.log.append(("sync",))

    def release_trace(self, device, tid):
        self.log.append(("release", tid))
        del self.traces[tid]


class FakeNet:
    """A member whose device graph is logits = k * x + k, built from fake ttnn ops."""

    def __init__(self, tt, k, split_input=False):
        self.tt, self.k, self.device, self.calls = tt, float(k), "dev", 0
        self.plan = type("Plan", (), {"split_input": split_input})()

    def upload(self, x):
        return self.tt.from_torch(x, device=self.device)

    def host_input(self, x):
        return self.tt.from_torch(x)

    def forward_device(self, y):
        self.calls += 1
        return self.tt.op(lambda v: self.k * v + self.k, y)

    def logits_to_host(self, t):
        return self.tt.to_torch(t)
