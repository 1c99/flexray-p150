from pathlib import Path

import numpy as np
import pytest

from tt_flexray import config
from tt_flexray.api import FleXray, InputError, prepare

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def test_defaults_are_the_pins():
    assert FleXray.DEFAULT_REVISION == config.WEIGHTS_REVISION
    assert FleXray.DEFAULT_MEMBERS == config.MEMBERS


def test_prepare_rejects_bytes_that_are_not_an_image():
    with pytest.raises(InputError) as e:
        prepare(b"not an image")
    assert e.value.status == 415


def test_unknown_backend_member_or_revision_is_refused():
    with pytest.raises(ValueError, match="backend"):
        FleXray.from_pretrained(backend="gpu")
    with pytest.raises(ValueError, match="unknown members"):
        FleXray.from_pretrained(backend="cpu_fp32", members=["flux999"])
    with pytest.raises(ValueError, match="pinned"):
        FleXray.from_pretrained(backend="cpu_fp32", revision="0" * 40)


@pytest.mark.weights
def test_cpu_fp32_reproduces_the_committed_sample_reference():
    import json
    model = FleXray.from_pretrained(backend="cpu_fp32")
    out = model((SAMPLES / "chest_pa_cc0.jpg").read_bytes())
    ref = json.loads((SAMPLES / "chest_pa_cc0.reference.json").read_text())
    assert out.masks.shape == (61, 256, 256) and out.masks.dtype == np.uint8
    assert {lab: int(out.masks[i].sum()) for i, lab in enumerate(out.labels)} == ref["pixels_per_label"]
    assert model.info["backend"] == "cpu_fp32" and model.info["weights"]["license"] == "cc-by-nc-4.0"


def test_package_exports_flexray_and_a_with_block_closes_it(monkeypatch):
    import tt_flexray
    from tt_flexray import api

    closed = []
    monkeypatch.setattr(api.FleXray, "close", lambda self: closed.append(self))
    model = api.FleXray.__new__(api.FleXray)
    with model as entered:
        assert entered is model
    assert tt_flexray.FleXray is api.FleXray and tt_flexray.FleXrayOutput is api.FleXrayOutput
    assert closed == [model]
