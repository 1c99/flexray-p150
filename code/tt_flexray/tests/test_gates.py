"""Every committed device run against the frozen gates (host only: reads eval/stage_pcc/*.json).

The gates were frozen on the gate split (chest_pa_cc0) only. Gate-split runs must pass every stage gate. Held-out
runs (hand_pa_cc0) are checked against the same gates and must fail exactly the stages listed in
HELDOUT_EXPECTED_FAILURES (README, "Which numbers are the port's"), so a held-out run that starts or stops failing
turns this suite red. Re-freezing the gates over both samples would loosen them and is the maintainer's decision."""
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
GATES_FILE = Path(__file__).with_name("test_pcc_device.gates.json")
RUNS = sorted((REPO / "eval" / "stage_pcc").glob("*.json"))
SPLIT_OF_SAMPLE = {"chest_pa_cc0": "gate", "hand_pa_cc0": "heldout"}
STAGES = [f"enc{i}" for i in range(7)] + [f"dec{i}" for i in range(6)] + ["logits"]
HELDOUT_EXPECTED_FAILURES = {
    "hand_pa_cc0__flux000__accurate": ["dec0"],
}


def passes(stage: dict, gate: dict) -> bool:
    """NaN-safe: a NaN or non-finite stage fails (comparisons with NaN are False)."""
    return bool(stage.get("finite")) and stage["pcc"] >= gate["pcc_min"] and stage["nrmse"] <= gate["nrmse_max"]


def failed_stages(run: dict, gates: dict):
    g = gates["profiles"][run["profile"]]["stages"]
    assert g, f"no stage gates for profile {run['profile']}"
    return [k for k in g if not passes(run["stages"][k], g[k])]


def _runs(control: bool, split: str = None):
    gates = json.loads(GATES_FILE.read_text())
    out = []
    for p in RUNS:
        r = json.loads(p.read_text())
        if bool(r["control"]) == control and (split is None or SPLIT_OF_SAMPLE[r["sample"]] == split):
            out.append(pytest.param(r, gates, id=p.stem))
    return out


def test_gates_exist_for_both_profiles():
    gates = json.loads(GATES_FILE.read_text())
    assert set(gates["profiles"]) == {"fast", "accurate"}
    for profile, g in gates["profiles"].items():
        assert list(g["stages"]) == STAGES, profile


def test_both_splits_have_runs():
    assert _runs(control=False, split="gate") and _runs(control=False, split="heldout") and _runs(control=True)


@pytest.mark.parametrize("run,gates", _runs(control=False, split="gate"))
def test_gate_split_run_passes_every_stage_gate(run, gates):
    assert failed_stages(run, gates) == []


@pytest.mark.parametrize("run,gates", _runs(control=False, split="heldout"))
def test_heldout_run_fails_exactly_the_documented_stages(run, gates):
    run_id = f"{run['sample']}__{run['member']}__{run['profile']}"
    assert failed_stages(run, gates) == HELDOUT_EXPECTED_FAILURES.get(run_id, [])


@pytest.mark.parametrize("run,gates", _runs(control=True))
def test_negative_control_fails_a_stage_gate(run, gates):
    assert failed_stages(run, gates), "a deliberately broken network passed every gate"


def test_nan_stage_fails():
    gate = {"pcc_min": 0.99, "nrmse_max": 0.1}
    assert not passes({"pcc": float("nan"), "nrmse": float("nan"), "finite": False}, gate)
    assert not passes({"pcc": float("nan"), "nrmse": 0.0, "finite": True}, gate)
