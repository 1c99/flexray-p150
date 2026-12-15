#!/usr/bin/env python3
"""Smoke test of a running flexray-p150 server. Standard library only, Python 3.9+, no numpy.

    python3 code/tt_flexray/server/smoke_test.py --url http://127.0.0.1:20000 --wait 600 --expect-backend cpu_fp32
    # a served container package, one serve profile (what code/scripts/container_smoke.sh runs):
    python3 code/tt_flexray/server/smoke_test.py --url http://127.0.0.1:20000 --wait 1800 \
        --manifest <out>/flexray-p150/tt_kernel_manifest.json --profile fast --expect-backend tt --out smoke.json

Collects every failure and prints one line, `PASS ...` or `FAIL ...`; exit code 0 or 1. Checks:
  * `/health` reports ok within `--wait` seconds; `/info` and `/v1/models` answer;
  * `/info.backend == --expect-backend` and `/info.profile == --profile` (or the manifest's default profile);
  * `POST /predict` of the shipped sample returns 200 with the documented keys;
  * the per-label pixel counts agree with `<sample>.reference.json` within REFERENCE_GATES (count disagreement =
    sum |count - reference| / sum reference over the foreground labels); `cpu_fp32` must match exactly;
  * a malformed request returns 400.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client  # noqa: E402

MODEL = "flexray-p150"
HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parent / "samples" / "chest_pa_cc0.jpg"
REFERENCE_GATES = {"max_count_disagreement": 0.02}
REQUIRED_KEYS = ("labels", "shape", "threshold", "members", "pixels_per_label", "masks", "timing_ms", "execution")
TIMING_KEYS = ("decode", "predict", "total")


def manifest_default_profile(path: Path) -> Optional[str]:
    text = path.read_text()
    if path.suffix == ".json":
        d = json.loads(text)
        return (d.get("container") or d).get("default_profile")  # tt-model nests it under "container"
    m = re.search(r"^default_profile:\s*['\"]?([\w-]+)", text, re.M)
    return m.group(1) if m else None


def compare(body: Dict[str, Any], ref: Dict[str, Any], backend: str) -> tuple:
    got, want = body["pixels_per_label"], ref["pixels_per_label"]
    fails = []
    if sorted(got) != sorted(want) or body["members"] != ref["members"]:
        return {}, [f"labels or members differ from the reference ({body['members']} vs {ref['members']})"]
    fg = [k for k in want if k != "background"]
    diff = sum(abs(got[k] - want[k]) for k in fg)
    metrics = {"count_disagreement": diff / max(1, sum(want[k] for k in fg)), "count_abs_diff": diff}
    if not metrics["count_disagreement"] <= REFERENCE_GATES["max_count_disagreement"]:
        fails.append(f"count_disagreement {metrics['count_disagreement']:.5f} > {REFERENCE_GATES['max_count_disagreement']}")
    if backend == "cpu_fp32" and diff != 0:
        fails.append(f"cpu_fp32 pixel counts differ from the reference by {diff}")
    return metrics, fails


def record_body(body: Dict[str, Any]) -> Dict[str, Any]:
    """The /predict body for --out, with each base64 array payload replaced by its sha256 and byte count."""
    out = dict(body)
    for k in ("masks", "probabilities"):
        v = body.get(k)
        if isinstance(v, dict) and isinstance(v.get("data"), str):
            raw = base64.b64decode(v["data"])
            out[k] = {"format": v.get("format"), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--reference", type=Path, help="default: <input stem>.reference.json next to the input")
    ap.add_argument("--expect-backend", default="tt", choices=("tt", "cpu_fp32"))
    ap.add_argument("--profile", help="serve profile under test (default: the manifest's default_profile)")
    ap.add_argument("--manifest", type=Path, help="tt_kernel_manifest.json or tt-model.yaml")
    ap.add_argument("--wait", type=float, default=0.0, help="seconds to wait for /health == ok")
    ap.add_argument("--out", type=Path, help="write the result (summary, metrics, /info, /predict body with array digests) here")
    a = ap.parse_args(argv)
    base, fails = a.url.rstrip("/"), []

    health = client.wait_ready(base, a.wait)
    if health.get("status") != "ok":
        print(f"FAIL {MODEL}: /health status={health.get('status')!r} after {a.wait:.0f} s (error: {health.get('error')})")
        return 1
    code, info = client.call(base, "/info", timeout=30)
    if code != 200 or not isinstance(info, dict):
        print(f"FAIL {MODEL}: /info HTTP {code}")
        return 1
    code, models = client.call(base, "/v1/models", timeout=30)
    if code != 200 or not (isinstance(models, dict) and models.get("data")):
        fails.append(f"/v1/models HTTP {code}")
    profile = a.profile or (manifest_default_profile(a.manifest) if a.manifest else None)
    if info.get("backend") != a.expect_backend:
        fails.append(f"/info.backend {info.get('backend')!r} != {a.expect_backend!r}")
    if profile and info.get("profile") != profile:
        fails.append(f"/info.profile {info.get('profile')!r} != {profile!r}")

    t0 = time.perf_counter()
    code, body = client.call(base, "/predict", client.build_request(str(a.input)))
    rtt_ms = (time.perf_counter() - t0) * 1e3
    metrics: Dict[str, Any] = {}
    if code != 200 or not isinstance(body, dict):
        fails.append(f"/predict HTTP {code}: {str(body)[:300]}")
        body = body if isinstance(body, dict) else {}
    else:
        fails += [f"missing key {k!r}" for k in REQUIRED_KEYS if k not in body]
        fails += [f"missing timing_ms.{k}" for k in TIMING_KEYS if k not in body.get("timing_ms", {})]
        ref_path = a.reference or a.input.with_name(a.input.stem + ".reference.json")
        if not fails:
            metrics, more = compare(body, json.loads(ref_path.read_text()), a.expect_backend)
            fails += more
    bad_code, bad_body = client.call(base, "/predict", {"image": "not base64 !!"}, timeout=60)
    if bad_code != 400:
        fails.append(f"malformed request: HTTP {bad_code}, expected 400 ({str(bad_body)[:120]})")

    summary = (f"backend={info.get('backend')} profile={info.get('profile')} device={json.dumps(info.get('device'))} "
               f"sample={a.input.name} " + " ".join(f"{k}={v:.6g}" for k, v in metrics.items()))
    line = f"{'FAIL' if fails else 'PASS'} {MODEL}: {summary}" + (f" | {'; '.join(fails)}" if fails else "")
    if a.out:
        a.out.write_text(json.dumps({"result": line, "pass": not fails, "fails": fails, "metrics": metrics,
                                     "reference_gates": REFERENCE_GATES, "rtt_ms": round(rtt_ms, 1), "info": info,
                                     "predict": record_body(body)}, indent=1) + "\n")
    print(line)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
