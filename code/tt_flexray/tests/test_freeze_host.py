"""scripts/freeze_gates.py: gates come from the gate split only and never from an empty or held-out run."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("freeze_gates", Path(__file__).resolve().parents[2] / "scripts" / "freeze_gates.py")
fg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fg)


def _stage_run(sample, stages, profile="fast"):
    return {"sample": sample, "profile": profile, "control": None, "source": sample, "stages": stages}


def _e2e(sample, profile, dice=0.99, agree=0.9999):
    return {"sample": sample, "profile": profile, "control": None, "members": ["m"] * 5, "mode": "cached",
            "mean_dice_fg": dice, "pixel_agreement": agree, "source": f"{sample}__{profile}"}


def test_propose_refuses_a_run_without_stages():
    assert fg.propose([_stage_run("chest_pa_cc0", {})], "fast") is None


def test_propose_ignores_heldout_runs():
    s = {"enc0": {"pcc": 0.99, "nrmse": 0.01, "finite": True}}
    assert fg.propose([_stage_run("hand_pa_cc0", s)], "fast") is None


def test_e2e_gates_come_from_the_gate_split_only():
    new = fg.propose_e2e([_e2e("chest_pa_cc0", "fast"), _e2e("hand_pa_cc0", "fast", dice=0.5)], {}, ("fast", "accurate"))
    assert set(new) == {"fast:gate.mean_dice_fg", "fast:gate.pixel_agreement"}


def test_e2e_freeze_respects_the_profile():
    new = fg.propose_e2e([_e2e("chest_pa_cc0", "fast"), _e2e("chest_pa_cc0", "accurate")], {}, ("fast",))
    assert set(new) == {"fast:gate.mean_dice_fg", "fast:gate.pixel_agreement"}


def test_e2e_freeze_never_overwrites_a_gate():
    old = {"fast:gate.mean_dice_fg": {"threshold": 0.98}}
    assert "fast:gate.mean_dice_fg" not in fg.propose_e2e([_e2e("chest_pa_cc0", "fast", dice=0.5)], old, ("fast",))


def test_e2e_freeze_refuses_a_non_finite_value():
    assert fg.propose_e2e([_e2e("chest_pa_cc0", "fast", dice=float("nan"))], {}, ("fast",)) == {}
