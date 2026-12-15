"""The traced ensemble gives the untraced members' bits, for two images through one capture.

Needs fast dispatch (no TT_METAL_SLOW_DISPATCH_MODE). FLEXRAY_PROFILE (default accurate) picks the profile,
FLEXRAY_MEMBERS (default all 5) the members, FLEXRAY_TRACE_OUT, when set, receives the comparison as JSON.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ttnn = pytest.importorskip("ttnn")
pytestmark = pytest.mark.device

from tt_flexray import config, runenv  # noqa: E402
from tt_flexray.reference.members import load_member  # noqa: E402
from tt_flexray.tt.layout import prepare_plan  # noqa: E402
from tt_flexray.tt.network import TTFlexrayUNet  # noqa: E402
from tt_flexray.tt.profiles import PROFILES  # noqa: E402
from tt_flexray.tt.trace import DEFAULT_TRACE_REGION_SIZE, TracedEnsemble  # noqa: E402

TENSORS = Path(__file__).resolve().parents[3] / "goldens" / "tensors"
SAMPLES = ("chest_pa_cc0", "hand_pa_cc0")


def test_traced_ensemble_equals_untraced_bitwise():
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
        pytest.fail("trace capture needs fast dispatch: unset TT_METAL_SLOW_DISPATCH_MODE")
    if not all((TENSORS / s / "input.npy").is_file() for s in SAMPLES):
        pytest.skip("goldens not generated (not in git): run scripts/make_goldens.py")
    profile = os.environ.get("FLEXRAY_PROFILE", "accurate")
    members = os.environ.get("FLEXRAY_MEMBERS", ",".join(config.MEMBERS)).split(",")
    x = {s: torch.from_numpy(np.load(TENSORS / s / "input.npy")) for s in SAMPLES}
    wall = {}
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=DEFAULT_TRACE_REGION_SIZE)
    try:
        nets = [TTFlexrayUNet(dev, prepare_plan(load_member(m), PROFILES[profile].split_input), PROFILES[profile])
                for m in members]
        eager = {}
        for s in SAMPLES:
            t0 = time.perf_counter()
            eager[s] = [n.forward(x[s]) for n in nets]
            wall[f"eager_{s}"] = time.perf_counter() - t0
        ens = TracedEnsemble(nets)
        try:
            t0 = time.perf_counter()
            ens.capture(x["chest_pa_cc0"])
            wall["capture"] = time.perf_counter() - t0
            traced = {}
            for s in SAMPLES:
                t0 = time.perf_counter()
                traced[s] = ens.run(x[s])
                wall[f"traced_{s}"] = time.perf_counter() - t0
        finally:
            ens.close()
        grid = dev.compute_with_storage_grid_size()
    finally:
        ttnn.close_device(dev)
    equal = {s: [bool(torch.equal(t, e)) for t, e in zip(traced[s], eager[s])] for s in SAMPLES}
    cross = [bool(torch.equal(t, e)) for t, e in zip(traced["hand_pa_cc0"], eager["chest_pa_cc0"])]
    res = {"profile": profile, "members": members, "backend": runenv.backend_label(),
           "dispatch": "worker (stock open_device)", "grid": f"{grid.x}x{grid.y}", "num_command_queues": 1,
           "trace_region_size": DEFAULT_TRACE_REGION_SIZE, "bitwise_equal": equal,
           "max_abs_diff": {s: [float((t - e).abs().max()) for t, e in zip(traced[s], eager[s])] for s in SAMPLES},
           "negative_control": {"traced_hand_equals_eager_chest": cross},
           "wall_s": {k: round(v, 3) for k, v in wall.items()}, "wall_label": runenv.wall_label()}
    if os.environ.get("FLEXRAY_TRACE_OUT"):
        Path(os.environ["FLEXRAY_TRACE_OUT"]).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))
    assert all(all(v) for v in equal.values()), res
    assert not any(cross), "the trace replays the captured input instead of the new one"
