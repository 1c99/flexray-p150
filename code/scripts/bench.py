"""Warm-call breakdown (decode, predict, total; p50/p99), or the card's speed table.

python scripts/bench.py [--host-only] [--n 3] [--members flux0375]
python scripts/bench.py --speed-table --profile accurate [--iters 20 --warmup 3 --port 20301]

--speed-table writes <EVIDENCE>/speed_table.<profile>.json (EVIDENCE: packaging/evidence/p150/wavefive-r7-9700x unless
FLEXRAY_EVIDENCE is set; tt_flexray/speed.py has the schema): the
served /predict row first (a uvicorn child on --port, before this process opens the device; it serves traced),
then the API untraced (timed, kept under trace.untraced_model_call), then the API's trace capture, the traced
model(jpeg_bytes) row with its masks and probabilities compared bitwise to the untraced call, and the device-only
replay row of that same trace. On ttsim the rows are labelled `sim`, never a speed.
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

from tt_flexray import config, runenv
from tt_flexray.api import FleXray, prepare

SAMPLE = Path(__file__).resolve().parents[1] / "tt_flexray" / "samples" / "chest_pa_cc0.jpg"
EVIDENCE = Path(os.environ.get("FLEXRAY_EVIDENCE")
                or Path(__file__).resolve().parents[2] / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x")


def breakdown(a):
    model = FleXray.from_pretrained(backend="cpu_fp32" if a.host_only else "tt", members=a.members)
    raw = SAMPLE.read_bytes()
    rows = {"decode": [], "predict": [], "total": []}
    try:
        model(raw)
        for _ in range(a.n):
            t0 = time.perf_counter()
            img = prepare(raw)
            t1 = time.perf_counter()
            model(img)
            t2 = time.perf_counter()
            rows["decode"].append((t1 - t0) * 1e3)
            rows["predict"].append((t2 - t1) * 1e3)
            rows["total"].append((t2 - t0) * 1e3)
    finally:
        model.close()
    if model.backend == "tt" and runenv.on_simulator():
        print("simulator: timings are not hardware latency")
    for k, v in rows.items():
        v = sorted(v)
        print(f"{k}: p50 {statistics.median(v):.1f} ms, p99 {v[min(len(v) - 1, int(0.99 * len(v)))]:.1f} ms, n {len(v)}")


def speed_table(a):
    import numpy as np
    import ttnn
    from tt_flexray import speed
    from tt_flexray.server.client import build_request
    from tt_flexray.tt.trace import DEFAULT_TRACE_REGION_SIZE

    sim = runenv.on_simulator()
    members = list(a.members or config.MEMBERS)
    rows, trace = {}, {}
    load = {"before": os.getloadavg()}
    if not a.skip_served:
        log = a.out.with_name(a.out.stem + ".server.log").open("w")
        env = {"FLEXRAY_PROFILE": a.profile, "FLEXRAY_MEMBERS": ",".join(members)}
        try:
            with speed.served(a.port, env, wait_s=a.server_wait, log=log) as base:
                from tt_flexray.server.client import call
                served_execution = (call(base, "/info", timeout=30)[1] or {}).get("execution")
                ms = speed.served_ms(base, build_request(str(SAMPLE)), a.iters, a.warmup)
                rows["served_predict"] = speed.row("served_predict", ms, warmup=a.warmup, simulator=sim, port=a.port,
                                                   execution=served_execution)
        except Exception as e:  # noqa: BLE001 -- a failed row is recorded, the other rows still run
            rows["served_predict"] = speed.failed("served_predict", e, port=a.port)
    raw = SAMPLE.read_bytes()
    model = FleXray.from_pretrained(backend="tt", profile=a.profile, members=members, trace=False)
    try:
        untraced_ms = speed.time_ms(lambda: model(raw), a.iters, a.warmup)
        eager = model(raw)
        if model.capture_trace():
            rows["model_call"] = speed.row("model_call", speed.time_ms(lambda: model(raw), a.iters, a.warmup),
                                           warmup=a.warmup, simulator=sim, execution=model.execution["path"])
            traced = model(raw)
            trace = {"captured": True, "api_execution": traced.execution,
                     "bitwise_equal": {"masks": bool(np.array_equal(traced.masks, eager.masks)),
                                       "probabilities": bool(np.array_equal(traced.probabilities,
                                                                            eager.probabilities))},
                     "untraced_model_call": {"warmup": a.warmup, **speed.summarize(untraced_ms)}}
            try:
                ms = speed.trace_replay_ms(ttnn, model._device, model._trace.trace_id, a.iters, a.warmup)
                rows["device_trace"] = speed.row("device_trace", ms, warmup=a.warmup, simulator=sim)
            except Exception as e:  # noqa: BLE001
                rows["device_trace"] = speed.failed("device_trace", e)
        else:
            err = RuntimeError(model.execution["reason"])
            rows["model_call"] = speed.failed("model_call", err)
            rows["device_trace"] = speed.failed("device_trace", err)
            trace = {"captured": False, "error": model.execution["reason"]}
        grid = model._device.compute_with_storage_grid_size()
    finally:
        model.close()
    load["after"] = os.getloadavg()
    cfg = {"profile": a.profile, "members": members, "image": SAMPLE.name,
           "device": {"type": "p150", "grid": f"{grid.x}x{grid.y}", "dispatch": "worker (stock open_device)",
                      "simulator": sim},
           "weights": {"repo": config.WEIGHTS_REPO, "revision": config.WEIGHTS_REVISION},
           "trace_region_size": DEFAULT_TRACE_REGION_SIZE, "host_loadavg_1_5_15": load,
           "fast_dispatch": not os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"), "simulator": sim}
    return {**speed.table(rows, cfg), "trace": trace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-only", action="store_true", help="cpu_fp32 backend")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--members", nargs="+")
    ap.add_argument("--speed-table", action="store_true", help="the card's speed rows for --profile (see above)")
    ap.add_argument("--profile", default="accurate", choices=("accurate", "fast"))
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--port", type=int, default=20301, help="--speed-table: private port of the served row")
    ap.add_argument("--server-wait", type=float, default=1800.0)
    ap.add_argument("--skip-served", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if not a.speed_table:
        return breakdown(a)
    a.out = a.out or EVIDENCE / f"speed_table.{a.profile}.json"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    res = speed_table(a)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({r["key"]: (r["status"], r.get("p50_ms"), r.get("error")) for r in res["rows"]}), res["trace"])


if __name__ == "__main__":
    main()
