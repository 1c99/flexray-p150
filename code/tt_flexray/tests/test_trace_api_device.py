"""The Python API with the members traced gives the untraced API's bits: masks and probabilities of both shipped
samples, model(jpeg_bytes) end to end, one device and one capture.

Needs fast dispatch and the pinned weights. FLEXRAY_PROFILE (default accurate) picks the profile, FLEXRAY_MEMBERS
(default all 5) the members, FLEXRAY_API_TRACE_OUT, when set, receives the comparison as JSON. It opens the device in
the pytest process, so its file name sorts after test_e2e_device.py, whose live test opens the device in a child.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

ttnn = pytest.importorskip("ttnn")
pytestmark = pytest.mark.device

from tt_flexray import config, runenv  # noqa: E402
from tt_flexray.api import FleXray  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
NAMES = ("chest_pa_cc0", "hand_pa_cc0")


def test_traced_api_equals_untraced_api_bitwise():
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
        pytest.fail("trace capture needs fast dispatch: unset TT_METAL_SLOW_DISPATCH_MODE")
    profile = os.environ.get("FLEXRAY_PROFILE", "accurate")
    members = os.environ.get("FLEXRAY_MEMBERS", ",".join(config.MEMBERS)).split(",")
    raw = {s: (SAMPLES / f"{s}.jpg").read_bytes() for s in NAMES}
    model = FleXray.from_pretrained(backend="tt", profile=profile, members=members, trace=False)
    try:
        untraced_info = model.info["execution"]
        eager = {s: model(raw[s]) for s in NAMES}
        captured = model.capture_trace()
        traced = {s: model(raw[s]) for s in NAMES}
        traced_info = model.info["execution"]
    finally:
        model.close()
    same = {s: {"masks": bool(np.array_equal(traced[s].masks, eager[s].masks)),
                "probabilities": bool(np.array_equal(traced[s].probabilities, eager[s].probabilities))}
            for s in NAMES}
    cross = bool(np.array_equal(traced["hand_pa_cc0"].probabilities, eager["chest_pa_cc0"].probabilities))
    res = {"profile": profile, "members": members, "backend": runenv.backend_label(),
           "dispatch": "worker (stock open_device)", "num_command_queues": 1,
           "path": {"untraced": [eager[s].execution for s in NAMES], "traced": [traced[s].execution for s in NAMES]},
           "execution": {"before_capture": untraced_info, "after_capture": traced_info},
           "bitwise_equal": same,
           "max_abs_prob_diff": {s: float(np.abs(traced[s].probabilities - eager[s].probabilities).max())
                                 for s in NAMES},
           "negative_control": {"traced_hand_equals_untraced_chest": cross},
           "predict_ms": {"untraced": {s: eager[s].timing_ms["predict"] for s in NAMES},
                          "traced": {s: traced[s].timing_ms["predict"] for s in NAMES}},
           "wall_label": runenv.wall_label()}
    if os.environ.get("FLEXRAY_API_TRACE_OUT"):
        Path(os.environ["FLEXRAY_API_TRACE_OUT"]).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))
    assert captured, traced_info
    assert res["path"] == {"untraced": ["untraced"] * 2, "traced": ["traced"] * 2}, res["path"]
    assert all(all(v.values()) for v in same.values()), res
    assert not cross, "the trace replays the captured input instead of the new one"
