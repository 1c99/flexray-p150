"""packaging/p150_run.sh smoke step: the server is started through speed.served (an occupied port is refused, the
child must still be the one serving) and server/smoke_test.py runs against it. Fakes stand in for the server."""
import functools
import importlib.util
from pathlib import Path

import pytest

from tt_flexray import speed

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("served_smoke", ROOT / "code" / "scripts" / "served_smoke.py")
served_smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(served_smoke)


class FakeProc:
    def __init__(self, exit_code=None):
        self.returncode, self.terminated = exit_code, False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0


def test_served_refuses_a_healthy_answer_when_its_own_child_has_exited():
    proc = FakeProc(exit_code=1)
    with pytest.raises(RuntimeError, match="exited with 1"):
        with speed.served(20301, {}, popen=lambda *a, **k: proc, ready=lambda base, s: {"status": "ok"},
                          probe=lambda base: {"status": "unreachable"}):
            pytest.fail("yielded a server that is not this process's child")


def test_smoke_fails_without_running_on_an_occupied_port(tmp_path):
    started, smoked = [], []
    served = functools.partial(speed.served, popen=lambda *a, **k: started.append(a) or FakeProc(),
                               ready=lambda base, s: {"status": "ok"}, probe=lambda base: {"status": "ok"})
    rc = served_smoke.main(["--port", "20301", "--profile", "fast", "--out", str(tmp_path / "s.json"),
                            "--log", str(tmp_path / "s.log")], served=served, smoke=lambda argv: smoked.append(argv))
    assert rc == 1 and started == [] and smoked == []


def test_smoke_runs_against_its_own_server_with_the_profile(tmp_path):
    started, smoked, proc = [], [], FakeProc()

    def popen(cmd, env, stdout=None, stderr=None):
        started.append(env)
        return proc

    served = functools.partial(speed.served, popen=popen, ready=lambda base, s: {"status": "ok"},
                               probe=lambda base: {"status": "unreachable"})
    out = tmp_path / "s.json"
    rc = served_smoke.main(["--port", "20301", "--profile", "fast", "--out", str(out), "--log", str(tmp_path / "s.log")],
                           served=served, smoke=lambda argv: smoked.append(argv) or 0)
    assert rc == 0 and started[0]["FLEXRAY_PROFILE"] == "fast" and proc.terminated
    argv = smoked[0]
    assert argv[argv.index("--url") + 1] == "http://127.0.0.1:20301"
    assert argv[argv.index("--profile") + 1] == "fast" and argv[argv.index("--expect-backend") + 1] == "tt"
    assert argv[argv.index("--out") + 1] == str(out)


def test_run_script_smoke_step_goes_through_served_smoke():
    text = (ROOT / "packaging" / "p150_run.sh").read_text()
    body = text[text.index("smoke() {"):text.index("\n}\n", text.index("smoke() {"))]
    assert "code/scripts/served_smoke.py" in body and "uvicorn" not in body
