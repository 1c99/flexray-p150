"""smoke_test.py --out keeps a committable record: array payloads become their sha256 and size (a full /predict
body with the 61 base64 masks is over 5 MB, which a package may not commit)."""
import base64
import hashlib
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "smoke_test", Path(__file__).resolve().parents[1] / "server" / "smoke_test.py")
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)


def test_record_body_replaces_array_payloads_by_their_digest_and_keeps_the_rest():
    raw = b"\x93NUMPY" + bytes(range(200))
    data = base64.b64encode(raw).decode()
    body = {"pixels_per_label": {"lungs": 3}, "masks": {"format": "npy-uint8-base64", "data": data},
            "probabilities": {"format": "npy-float16-base64", "data": data}}
    rec = smoke.record_body(body)
    for k in ("masks", "probabilities"):
        assert rec[k] == {"format": body[k]["format"], "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    assert rec["pixels_per_label"] == {"lungs": 3}
    assert body["masks"]["data"] == data, "the response itself is not modified"


def test_record_body_leaves_an_error_body_alone():
    assert smoke.record_body({"detail": "bad"}) == {"detail": "bad"}
