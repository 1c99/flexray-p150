"""The committed p150 run (packaging/evidence/p150/wavefive-r7-9700x) against the frozen gates, host only.

Same rules as the ttsim records: gate-split runs pass every gate, held-out runs fail exactly the documented gates,
negative controls fail. The documented p150 held-out failures are the ttsim ones; a p150 run that starts or stops
failing turns this suite red. Every record must say it ran on the p150, and the trace must equal the untraced run."""
import json
from pathlib import Path

import pytest

from tt_flexray import speed
from tt_flexray.tests.test_e2e_device import HELDOUT_EXPECTED_FAILURES as E2E_HELDOUT_TTSIM, gate_failures
from tt_flexray.tests.test_gates import (GATES_FILE, HELDOUT_EXPECTED_FAILURES as STAGE_HELDOUT_TTSIM,
                                         SPLIT_OF_SAMPLE, failed_stages)

P150 = Path(__file__).resolve().parents[3] / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x"
GATES = json.loads(GATES_FILE.read_text())
STAGE_HELDOUT_P150 = dict(STAGE_HELDOUT_TTSIM)
E2E_HELDOUT_P150 = {}


def _records(sub):
    return [pytest.param(json.loads(p.read_text()), p.stem, id=p.stem) for p in sorted((P150 / sub).glob("*.json"))]


pytestmark = pytest.mark.skipif(not (P150 / "stage_pcc").is_dir(), reason="no p150 run committed")


@pytest.mark.parametrize("run,name", _records("stage_pcc"))
def test_p150_stage_run_meets_the_frozen_gates_as_documented(run, name):
    assert run["backend"] == "tt (p150)" and "wall_s" in run
    fails = failed_stages(run, GATES)
    if run["control"]:
        assert fails, "a deliberately broken network passed every gate on the p150"
    elif SPLIT_OF_SAMPLE[run["sample"]] == "gate":
        assert fails == []
    else:
        assert fails == STAGE_HELDOUT_P150.get(f"{run['sample']}__{run['member']}__{run['profile']}", [])


def test_p150_has_every_member_sample_and_profile():
    names = {p.stem for p in (P150 / "stage_pcc").glob("*.json")}
    want = {f"{s}__{m}__{p}" for s in SPLIT_OF_SAMPLE for m in ("flux0375", "flux000", "flux025", "flux050", "flux075")
            for p in ("fast", "accurate")}
    assert want <= names, sorted(want - names)


@pytest.mark.parametrize("res,name", _records("e2e") + _records("e2e_flagship"))
def test_p150_e2e_record_meets_the_gate_split_gates_as_documented(res, name):
    assert res["backend"] == "tt (p150)"
    fails = [f.split()[0] for f in gate_failures(res)]
    if res.get("control"):
        assert fails, "a broken network passed the e2e gates on the p150"
    elif SPLIT_OF_SAMPLE[res["sample"]] == "gate":
        assert fails == []
    else:
        assert fails == E2E_HELDOUT_P150.get(name, [])


def test_p150_documented_held_out_failures_are_the_ttsim_ones():
    assert STAGE_HELDOUT_P150 == STAGE_HELDOUT_TTSIM
    assert E2E_HELDOUT_P150 == E2E_HELDOUT_TTSIM


@pytest.mark.parametrize("profile", speed.PROFILES)
def test_p150_trace_equals_the_untraced_run_bitwise(profile):
    t = json.loads((P150 / f"trace_equal.{profile}.json").read_text())
    assert t["backend"] == "tt (p150)" and len(t["members"]) == 5
    assert all(all(v) for v in t["bitwise_equal"].values()), t["bitwise_equal"]
    assert not any(t["negative_control"]["traced_hand_equals_eager_chest"])


def test_p150_device_logits_equal_the_ttsim_ones():
    vs = json.loads((P150 / "logits_vs_ttsim.json").read_text())
    assert vs["compared"] == vs["bitwise_equal"] == 23 and vs["p150_only"] == 0


@pytest.mark.parametrize("profile", speed.PROFILES)
def test_p150_served_smoke_passed(profile):
    t = json.loads((P150 / f"server_smoke.{profile}.json").read_text())
    assert t["pass"] and t["info"]["backend"] == "tt" and t["info"]["profile"] == profile


@pytest.mark.parametrize("profile", speed.PROFILES)
def test_p150_speed_table_is_measured_on_the_card(profile):
    t = json.loads((P150 / f"speed_table.{profile}.json").read_text())
    assert t["schema"] == speed.SCHEMA and t["config"]["profile"] == profile and not t["config"]["simulator"]
    assert [r["status"] for r in t["rows"]] == ["measured"] * len(speed.ROWS), [r.get("error") for r in t["rows"]]
    assert t["trace"]["api_execution"] == "traced" and all(t["trace"]["bitwise_equal"].values()), t["trace"]
    assert [r.get("execution") for r in t["rows"]][1] == "traced"


@pytest.mark.parametrize("profile", speed.PROFILES)
def test_p150_traced_api_equals_the_untraced_api_bitwise(profile):
    t = json.loads((P150 / f"api_trace_equal.{profile}.json").read_text())
    assert t["backend"] == "tt (p150)" and len(t["members"]) == 5 and t["profile"] == profile
    assert t["path"] == {"untraced": ["untraced"] * 2, "traced": ["traced"] * 2}
    assert all(all(v.values()) for v in t["bitwise_equal"].values()), t["bitwise_equal"]
    assert not t["negative_control"]["traced_hand_equals_untraced_chest"]
