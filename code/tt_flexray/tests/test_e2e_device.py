"""End-to-end on the device: the upstream segmenter with TT members on a shipped sample, scored against the fp32
masks of the same members. Gates: test_e2e_device.gates.json (the checker's e2e gates layout), frozen on the gate split
(chest_pa_cc0) only. The host test checks every committed e2e result (eval/e2e/*.json) against the gate-split
gates of its profile: gate-split results must pass, held-out results (hand_pa_cc0) must fail exactly the metrics in
HELDOUT_EXPECTED_FAILURES. A missing gate is a failure."""
import json
import math
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
GATES = json.loads(Path(__file__).with_name("test_e2e_device.gates.json").read_text())["gates"]
SPLIT_OF_SAMPLE = {"chest_pa_cc0": "gate", "hand_pa_cc0": "heldout"}
HELDOUT_EXPECTED_FAILURES = {}


def _key(profile, metric):
    return f"gate.{metric}" if profile == "accurate" else f"{profile}:gate.{metric}"


def gate_failures(res: dict):
    """A NaN probability thresholds to False and could hide in Dice, so the probability metrics must be finite."""
    out = [f"{k} {res.get(k)} not finite" for k in ("prob_pcc", "prob_nrmse", "max_abs_prob_diff")
           if not math.isfinite(res.get(k, float("nan")))]
    for metric in ("mean_dice_fg", "pixel_agreement"):
        g = GATES.get(_key(res["profile"], metric))
        if g is None:
            out.append(f"{metric}: no gate {_key(res['profile'], metric)}")
            continue
        v = res[metric]
        ok = v >= g["threshold"] if g["direction"] == "min" else v <= g["threshold"]
        if not ok:   # NaN fails: both comparisons are False
            out.append(f"{metric} {v} vs {g['direction']} {g['threshold']}")
    return out


def _committed(control: bool, split: str = None):
    for p in sorted((REPO / "eval" / "e2e").glob("*.json")):
        r = json.loads(p.read_text())
        if bool(r.get("control")) == control and (split is None or SPLIT_OF_SAMPLE[r["sample"]] == split):
            yield pytest.param(r, p.stem, id=p.stem)


def test_gates_are_frozen_on_the_gate_split_only():
    doc = json.loads(Path(__file__).with_name("test_e2e_device.gates.json").read_text())
    assert doc["_frozen_on"] == "gate-split-only"
    assert all(k.split(":")[-1].startswith("gate.") for k in GATES), sorted(GATES)
    assert {_key(p, m) for p in ("fast", "accurate") for m in ("mean_dice_fg", "pixel_agreement")} <= set(GATES)


def test_a_missing_gate_fails():
    assert gate_failures({"sample": "chest_pa_cc0", "profile": "nope", "mean_dice_fg": 1.0, "pixel_agreement": 1.0})


@pytest.mark.parametrize("res,name", list(_committed(False, "gate")))
def test_committed_gate_split_e2e_result_passes_its_gates(res, name):
    assert gate_failures(res) == []


@pytest.mark.parametrize("res,name", list(_committed(False, "heldout")))
def test_committed_heldout_e2e_result_fails_exactly_the_documented_metrics(res, name):
    assert [f.split()[0] for f in gate_failures(res)] == HELDOUT_EXPECTED_FAILURES.get(name, [])


@pytest.mark.parametrize("res,name", list(_committed(True)))
def test_committed_negative_control_fails_its_gates(res, name):
    assert gate_failures(res), "a broken network passed the e2e gates"


@pytest.mark.device
@pytest.mark.parametrize("sample", ["chest_pa_cc0"])
def test_live_flagship_through_the_upstream_segmenter(sample, tmp_path):
    """The record goes to FLEXRAY_E2E_OUT (else a temporary directory), never into the committed eval/e2e."""
    pytest.importorskip("ttnn")
    import subprocess
    import sys
    profile = os.environ.get("FLEXRAY_PROFILE", "accurate")
    out = Path(os.environ.get("FLEXRAY_E2E_OUT") or tmp_path).resolve()   # the script runs with cwd code/
    subprocess.run([sys.executable, str(REPO / "code" / "scripts" / "e2e_dice.py"), "--sample", sample, "--profile",
                    profile, "--members", "flux0375", "--live", "--out-dir", str(out)], check=True, cwd=REPO / "code")
    res = json.loads((out / f"{sample}__{profile}__1members__live.json").read_text())
    assert gate_failures(res) == []


def test_a_non_finite_probability_fails():
    ok = {"sample": "chest_pa_cc0", "profile": "accurate", "mean_dice_fg": 1.0, "pixel_agreement": 1.0,
          "prob_pcc": 1.0, "prob_nrmse": 0.0, "max_abs_prob_diff": 0.0}
    assert gate_failures(ok) == []
    assert gate_failures(ok | {"prob_nrmse": float("nan")})
    assert gate_failures(ok | {"max_abs_prob_diff": float("inf")})
