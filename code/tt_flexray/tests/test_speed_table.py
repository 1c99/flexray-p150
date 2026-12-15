"""Speed-table harness on the host: statistics, the traced ensemble, trace replay timing, the served row and the card
rows. Fakes stand in for ttnn, the member networks and the server process; no device, no weights."""
import itertools
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tt_flexray import speed
from tt_flexray.tests.fakes import FakeNet, FakeTtnn
from tt_flexray.tt.trace import TracedEnsemble

ROOT = Path(__file__).resolve().parents[3]


class Clock:
    """perf_counter stand-in: each read advances by the next step (seconds)."""

    def __init__(self, steps):
        self.t, self.steps = 0.0, itertools.cycle(steps)

    def __call__(self):
        self.t += next(self.steps)
        return self.t


def test_summarize_reports_n_p50_p90_min_max():
    s = speed.summarize([float(v) for v in range(1, 11)])
    assert s == {"n": 10, "p50_ms": 5.5, "p90_ms": 9.1, "min_ms": 1.0, "max_ms": 10.0, "mean_ms": 5.5}


def test_summarize_refuses_no_samples():
    with pytest.raises(ValueError):
        speed.summarize([])


def test_time_ms_drops_warmup_calls_and_keeps_n():
    calls = []
    ms = speed.time_ms(lambda: calls.append(1), n=3, warmup=2, clock=Clock([0.010, 0.002]))
    assert len(calls) == 5 and ms == pytest.approx([2.0, 2.0, 2.0])


def ensemble(n=3):
    tt = FakeTtnn()
    nets = [FakeNet(tt, k + 1) for k in range(n)]
    return tt, nets, TracedEnsemble(nets, ttnn_mod=tt)


def test_traced_ensemble_replay_follows_each_new_input_for_every_member():
    tt, nets, ens = ensemble()
    a, b = torch.arange(8.0).reshape(1, 2, 2, 2), torch.full((1, 2, 2, 2), -3.0)
    ens.capture(a)
    assert [torch.equal(o, n.k * a + n.k) for o, n in zip(ens.run(a), nets)] == [True] * 3
    assert [torch.equal(o, n.k * b + n.k) for o, n in zip(ens.run(b), nets)] == [True] * 3
    assert [n.calls for n in nets] == [1, 1, 1], "graphs are built once, at capture"


def test_traced_ensemble_uses_one_queue_one_persistent_input_and_keeps_it_alive():
    tt, nets, ens = ensemble()
    x = torch.ones(1, 1, 2, 2)
    ens.capture(x)
    ens.run(x)
    assert {e[1] for e in tt.log if e[0] in ("begin", "end", "execute", "h2d")} == {0}
    assert tt.log.count(("from_torch", True)) == 1, "one device input buffer for all members"
    assert ens.input.alive and all(o.alive for o in ens.outputs)


def test_traced_ensemble_refuses_members_with_different_input_layouts():
    tt = FakeTtnn()
    with pytest.raises(ValueError, match="split_input"):
        TracedEnsemble([FakeNet(tt, 1, False), FakeNet(tt, 2, True)], ttnn_mod=tt)


def test_traced_ensemble_capture_twice_is_refused_and_close_releases():
    tt, nets, ens = ensemble()
    ens.capture(torch.ones(1, 1, 2, 2))
    with pytest.raises(RuntimeError):
        ens.capture(torch.ones(1, 1, 2, 2))
    tid = ens.trace_id
    ens.close()
    assert ("release", tid) in tt.log and tid not in tt.traces
    ens.close()
    with pytest.raises(RuntimeError):
        ens.run(torch.ones(1, 1, 2, 2))


def test_traced_ensemble_releases_a_capture_whose_graph_raised():
    tt, nets, ens = ensemble()

    def boom(y):
        raise RuntimeError("graph failed")

    nets[1].forward_device = boom
    with pytest.raises(RuntimeError, match="graph failed"):
        ens.capture(torch.ones(1, 1, 2, 2))
    assert tt.recording is None, "end_trace_capture ran"
    ens.close()
    assert not tt.traces


def test_trace_replay_ms_times_execute_plus_synchronize_only():
    tt = FakeTtnn()
    tid = tt.begin_trace_capture(None)
    tt.end_trace_capture(None, tid)
    tt.log.clear()
    ms = speed.trace_replay_ms(tt, None, tid, n=4, warmup=1, clock=Clock([0.001, 0.0005]))
    assert len(ms) == 4 and ms == pytest.approx([0.5] * 4)
    assert tt.log == [("execute", 0, False), ("sync",)] * 5


def test_row_status_says_measured_only_off_the_simulator():
    assert speed.row("model_call", [1.0, 2.0], warmup=1, simulator=False)["status"] == "measured"
    assert speed.row("model_call", [1.0, 2.0], warmup=1, simulator=True)["status"] == "sim"


def test_table_fills_missing_rows_as_not_run_and_refuses_unknown_keys():
    t = speed.table({"model_call": speed.row("model_call", [3.0], warmup=0, simulator=False)}, {"profile": "fast"})
    assert t["schema"] == speed.SCHEMA and t["config"]["profile"] == "fast" and t["config"]["batch"] == 1
    assert [r["key"] for r in t["rows"]] == list(speed.ROWS)
    assert [r["status"] for r in t["rows"]] == ["not_run", "measured", "not_run"]
    with pytest.raises(KeyError):
        speed.table({"nope": {}}, {})


def _measured(profile, base):
    rows = {k: speed.row(k, [base + i, base + i + 1], warmup=1, simulator=False) for i, k in enumerate(speed.ROWS)}
    return speed.table(rows, {"profile": profile})


def test_render_has_one_column_per_profile_and_times_only_measured_rows():
    lines = speed.render({"accurate": _measured("accurate", 10.0), "fast": None})
    assert lines[0] == "| Metric | `accurate` (default) | `fast` |"
    assert lines[1] == "|---|---:|---:|"
    assert len(lines) == 2 + len(speed.ROWS)
    assert "**10.5 ms p50**" in lines[2] and speed.NOT_YET_RUN in lines[2]
    sim = speed.table({"model_call": speed.row("model_call", [5.0], warmup=0, simulator=True)}, {"profile": "fast"})
    assert "5.0 ms" not in "\n".join(speed.render({"accurate": None, "fast": sim}))


def test_render_shows_a_failed_row_as_failed():
    t = speed.table({"device_trace": speed.failed("device_trace", RuntimeError("trace region too small"))},
                    {"profile": "fast"})
    assert "failed on p150 (`RuntimeError: trace region too small`)" in speed.render({"accurate": None, "fast": t})[2]


def test_served_refuses_the_shared_port():
    with pytest.raises(ValueError, match="shared serving port"):
        with speed.served(speed.SHARED_PORT, {}):
            pass


class FakeProc:
    def __init__(self, exit_code=None):
        self.returncode, self.terminated, self.killed = exit_code, False, False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.killed = True


def test_served_starts_the_tt_app_on_the_private_port_and_always_stops_it():
    started = []
    proc = FakeProc()

    def popen(cmd, env, stdout=None, stderr=None):
        started.append((cmd, env))
        return proc

    with speed.served(20301, {"FLEXRAY_PROFILE": "fast"}, popen=popen, ready=lambda base, s: {"status": "ok"}) as base:
        assert base == "http://127.0.0.1:20301"
    cmd, env = started[0]
    assert "tt_flexray.server.app:app" in cmd and cmd[cmd.index("--port") + 1] == "20301"
    assert env["FLEXRAY_BACKEND"] == "tt" and env["FLEXRAY_PROFILE"] == "fast"
    assert proc.terminated


def test_served_reports_a_server_that_died_before_ready():
    proc = FakeProc(exit_code=3)
    with pytest.raises(RuntimeError, match="exited with 3"):
        with speed.served(20301, {}, popen=lambda *a, **k: proc, ready=lambda base, s: {"status": "unreachable"}):
            pass
    assert proc.terminated


def test_served_ms_fails_on_a_non_200_reply():
    with pytest.raises(RuntimeError, match="503"):
        speed.served_ms("http://x", {}, n=1, warmup=0, post=lambda base, path, body, timeout: (503, "busy"))


def test_card_writer_splices_both_profiles_between_the_markers(tmp_path):
    for p, base in (("accurate", 10.0), ("fast", 20.0)):
        (tmp_path / f"speed_table.{p}.json").write_text(json.dumps(_measured(p, base)))
    card = tmp_path / "tt-model.yaml"
    card.write_text("card:\n  performance: |\n    text\n    <!-- speed-table:begin -->\n    STALE-ROW\n"
                    "    <!-- speed-table:end -->\n    after\n")
    r = subprocess.run([sys.executable, str(ROOT / "packaging" / "speed_table.py"), "--evidence", str(tmp_path),
                        "--card", str(card), "--write-card"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = card.read_text()
    assert "STALE-ROW" not in text and "    | Metric | `accurate` (default) | `fast` |\n" in text
    assert "**10.5 ms p50**" in text and "**20.5 ms p50**" in text and text.endswith("    after\n")
    r = subprocess.run([sys.executable, str(ROOT / "packaging" / "speed_table.py"), "--evidence", str(tmp_path),
                        "--card", str(card), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_served_refuses_a_port_that_already_answers():
    started = []
    with pytest.raises(RuntimeError, match="already answers"):
        with speed.served(20301, {}, popen=lambda *a, **k: started.append(a) or FakeProc(),
                          ready=lambda base, s: {"status": "ok"}, probe=lambda base: {"status": "ok"}):
            pass
    assert started == [], "nothing is spawned on an occupied port"
