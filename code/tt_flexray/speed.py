"""The card's speed table: three warm batch-1 rows per serve profile, in the shape of the rad-dino-p150 package.

A table is `{"schema", "config", "rows": [row x 3]}` for one profile; a row is `{key, what, status, warmup, n,
p50_ms, p90_ms, min_ms, max_ms, mean_ms, error}` with status `measured` (a p150), `sim` (ttsim: not a speed),
`failed` or `not_run`. `render` turns the per-profile tables into the card's markdown rows; only `measured` rows
show a time. `code/scripts/bench.py --speed-table` fills one table; `packaging/speed_table.py` writes the card.
"""
import contextlib
import os
import subprocess
import sys
import time

import numpy as np

SCHEMA = "flexray-p150/speed-table/1"
PROFILES = ("accurate", "fast")   # card column order; accurate is the default profile
ROWS = {
    "device_trace": "Device trace replay: the 5 member UNets, 256 x 256 input on device, logits left on device "
                    "(`ttnn.execute_trace` + `synchronize_device`)",
    "model_call": "Python `model(jpeg_bytes)` call: decode + upstream preprocessing + the 5 members as one trace "
                  "replay (upload, replay, readback) + ensemble mean + threshold",
    "served_predict": "Served `POST /predict` (members traced), HTTP client wall (base64 JPEG in JSON, 61 masks out)",
}
NOT_YET_RUN = "runs on p150; not yet run"
PRIVATE_PORT = 20301
SHARED_PORT = 20000
READY_POLL_S = 10.0


def summarize(ms):
    if not ms:
        raise ValueError("no samples")
    a = np.asarray(ms, dtype=float)
    r = lambda v: round(float(v), 3)  # noqa: E731
    return {"n": len(a), "p50_ms": r(np.percentile(a, 50)), "p90_ms": r(np.percentile(a, 90)), "min_ms": r(a.min()),
            "max_ms": r(a.max()), "mean_ms": r(a.mean())}


def time_ms(fn, n, warmup, clock=time.perf_counter):
    out = []
    for i in range(warmup + n):
        t0 = clock()
        fn()
        dt = (clock() - t0) * 1e3
        if i >= warmup:
            out.append(dt)
    return out


def trace_replay_ms(ttnn, device, trace_id, n, warmup, cq_id=0, clock=time.perf_counter):
    """Device-only time of one replay: non-blocking execute_trace, then wait for the device. No H2D, no readback."""
    def once():
        ttnn.execute_trace(device, trace_id, cq_id=cq_id, blocking=False)
        ttnn.synchronize_device(device)

    return time_ms(once, n, warmup, clock)


def row(key, ms, *, warmup, simulator, **extra):
    return {"key": key, "what": ROWS[key], "status": "sim" if simulator else "measured", "warmup": warmup,
            **summarize(ms), "error": None, **extra}


def failed(key, err, **extra):
    return {"key": key, "what": ROWS[key], "status": "failed", "error": f"{type(err).__name__}: {err}", **extra}


def not_run(key):
    return {"key": key, "what": ROWS[key], "status": "not_run", "error": None}


def table(rows, config):
    unknown = set(rows) - set(ROWS)
    if unknown:
        raise KeyError(f"unknown rows {sorted(unknown)}")
    cfg = {"batch": 1, "warm": True, "num_command_queues": 1, **config}
    return {"schema": SCHEMA, "config": cfg, "rows": [rows.get(k) or not_run(k) for k in ROWS]}


def _cell(r):
    if r["status"] == "measured":
        return f"**{r['p50_ms']:.1f} ms p50** · {r['p90_ms']:.1f} ms p90 · N={r['n']}"
    if r["status"] == "failed":
        return f"failed on p150 (`{r['error'][:120]}`)"
    return NOT_YET_RUN


def render(tables):
    """Markdown rows for the card from {profile: table or None}: header, separator, one row per key."""
    cols = [p for p in PROFILES if p in tables]
    head = " | ".join(f"`{p}` (default)" if p == "accurate" else f"`{p}`" for p in cols)
    lines = [f"| Metric | {head} |", "|---" + "|---:" * len(cols) + "|"]
    by = {p: {r["key"]: r for r in (tables[p] or {"rows": [not_run(k) for k in ROWS]})["rows"]} for p in cols}
    for k, what in ROWS.items():
        lines.append(f"| {what} | " + " | ".join(_cell(by[p].get(k) or not_run(k)) for p in cols) + " |")
    return lines


def _probe(base):
    from tt_flexray.server.client import call
    try:
        return call(base, "/health", timeout=2)[1]
    except OSError as e:
        return {"status": "unreachable", "error": str(e)}


@contextlib.contextmanager
def served(port, env, wait_s=3600.0, popen=subprocess.Popen, ready=None, log=None, probe=_probe):
    """uvicorn serving tt_flexray.server.app on 127.0.0.1:port with the tt backend; yields the base URL and always
    stops the server. Start it before this process opens the device: on a p150 a process keeps the device until it
    exits, even after close_device, so a server started later waits on the device forever."""
    if port == SHARED_PORT:
        raise ValueError(f"port {SHARED_PORT} is the shared serving port; use a private one such as {PRIVATE_PORT}")
    if ready is None:
        from tt_flexray.server.client import wait_ready as ready
    base = f"http://127.0.0.1:{port}"
    seen = probe(base)
    if not (isinstance(seen, dict) and seen.get("status") == "unreachable"):
        raise RuntimeError(f"{base} already answers ({str(seen)[:120]}); a row timed there would not be this server's")
    cmd = [sys.executable, "-m", "uvicorn", "--host", "127.0.0.1", "--port", str(port), "--lifespan", "on",
           "tt_flexray.server.app:app"]
    proc = popen(cmd, env={**os.environ, **env, "FLEXRAY_BACKEND": "tt"}, stdout=log,
                 stderr=subprocess.STDOUT if log else None)
    try:
        deadline = time.monotonic() + wait_s
        while True:
            health = ready(base, min(READY_POLL_S, max(0.0, deadline - time.monotonic())))
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode} before it was ready: {health}")
            if health.get("status") == "ok":
                break
            if health.get("status") == "error" or time.monotonic() >= deadline:
                raise RuntimeError(f"server not ready after {wait_s:.0f} s: {health}")
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def served_ms(base, body, n, warmup, post=None, clock=time.perf_counter):
    if post is None:
        from tt_flexray.server.client import call as post

    def once():
        code, resp = post(base, "/predict", body, timeout=1800)
        if code != 200:
            raise RuntimeError(f"POST /predict returned {code}: {str(resp)[:200]}")

    return time_ms(once, n, warmup, clock)
