import base64
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tt_flexray.api import FleXrayOutput
from tt_flexray.server.app import create_app, parse_mesh_shape

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "hand_pa_cc0.jpg"


class _Fake:
    backend, profile = "cpu_fp32", None
    info = {"backend": "cpu_fp32", "profile": None, "weights": {"repo": "VictorButoi/flexray"},
            "execution": {"path": "traced", "reason": "fake"}}

    def __init__(self, value=0.7):
        self.value = value

    def __call__(self, image, threshold=0.5):
        p = np.full((2, 4, 4), self.value, np.float32)
        return FleXrayOutput(labels=["background", "a"], masks=(p >= threshold).astype(np.uint8), probabilities=p,
                             threshold=threshold, members=["flux0375"], timing_ms={"predict": 1.0},
                             execution="traced")

    def close(self):
        pass


def _client(model):
    app = create_app()
    app.state.flexray.model_factory = lambda: model
    return TestClient(app)


def test_mesh_shape_forms():
    assert parse_mesh_shape("1x1") == parse_mesh_shape("(1, 1)") == parse_mesh_shape("1,1") == (1, 1)


def test_predict_returns_masks_counts_and_timings():
    with _client(_Fake()) as c:
        r = c.post("/predict", json={"image": base64.b64encode(SAMPLE.read_bytes()).decode()})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["pixels_per_label"] == {"background": 16, "a": 16}
        assert {"decode", "predict", "total"} <= set(body["timing_ms"])
        assert body["execution"] == "traced"
        info = c.get("/info").json()
        assert info["backend"] == "cpu_fp32" and info["execution"]["path"] == "traced"


@pytest.mark.parametrize("payload,code", [({"image": "not base64 !!"}, 400),
                                          ({"image": base64.b64encode(b"xx").decode()}, 415),
                                          ({"image": "", "threshold": 0.5}, 400),
                                          ({"image": base64.b64encode(SAMPLE.read_bytes()).decode(), "threshold": 2}, 400)])
def test_bad_requests_are_rejected(payload, code):
    with _client(_Fake()) as c:
        assert c.post("/predict", json=payload).status_code == code


def test_non_finite_output_is_a_500():
    with _client(_Fake(float("nan"))) as c:
        r = c.post("/predict", json={"image": base64.b64encode(SAMPLE.read_bytes()).decode()})
        assert r.status_code == 500 and "non-finite" in r.text


def test_models_lists_the_loaded_weights_repo():
    m = _Fake()
    m.info = {**_Fake.info, "weights": {"repo": "someone/other-flexray"}}
    with _client(m) as c:
        r = c.get("/v1/models")
        assert r.status_code == 200, r.text
        assert r.json()["data"][0]["id"] == "someone/other-flexray"
