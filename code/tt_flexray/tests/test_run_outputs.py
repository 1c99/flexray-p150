"""Device-run records name the hardware they ran on and land where the caller points them, so a p150 run never
overwrites or poses as a committed ttsim run (eval/stage_pcc, eval/e2e, goldens/tensors/<sample>/tt_<profile>)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from tt_flexray import runenv

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
TENSORS = Path(__file__).resolve().parents[3] / "goldens" / "tensors"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_backend_label_names_the_simulator_only_when_it_is_loaded():
    assert runenv.backend_label({"TT_METAL_SIMULATOR": "/opt/ttsim/libttsim.so"}) == "tt (ttsim)"
    assert runenv.backend_label({}) == "tt (p150)"
    assert runenv.backend_label({"TT_METAL_SIMULATOR": ""}) == "tt (p150)"


def test_wall_times_are_labelled_by_where_they_ran():
    assert runenv.wall_label({"TT_METAL_SIMULATOR": "x"}) == "sim wall-clock times on ttsim, not hardware speed"
    assert runenv.wall_label({}) == "p150 wall-clock times; the first call of a process includes kernel compile"


def test_stage_pcc_paths_follow_the_requested_directories(tmp_path):
    sp = _script("stage_pcc")
    out, logits = sp.output_paths("hand_pa_cc0", "flux000", "fast", None, out_dir=tmp_path / "r",
                                  logits_root=tmp_path / "l")
    assert out == tmp_path / "r" / "hand_pa_cc0__flux000__fast.json"
    assert logits == tmp_path / "l" / "hand_pa_cc0" / "tt_fast" / "flux000_logits.npy"
    out, logits = sp.output_paths("chest_pa_cc0", "flux0375", "fast", "swap_skip")
    assert out == sp.REPO / "eval" / "stage_pcc" / "chest_pa_cc0__flux0375__fast__swap_skip.json"
    assert logits == sp.TENSORS / "chest_pa_cc0" / "tt_fast" / "flux0375__swap_skip_logits.npy"


def test_cached_e2e_reads_logits_and_writes_its_record_where_pointed(tmp_path, monkeypatch):
    if not (TENSORS / "hand_pa_cc0" / "flux0375" / "logits.npy").is_file():
        pytest.skip("fp32 goldens not generated (not in git): run scripts/make_goldens.py")
    e2e = _script("e2e_dice")
    ref = np.load(TENSORS / "hand_pa_cc0" / "flux0375" / "logits.npy")
    (tmp_path / "l" / "hand_pa_cc0" / "tt_fast").mkdir(parents=True)
    np.save(tmp_path / "l" / "hand_pa_cc0" / "tt_fast" / "flux0375_logits.npy", ref)
    monkeypatch.delenv("TT_METAL_SIMULATOR", raising=False)
    e2e.main(["--sample", "hand_pa_cc0", "--profile", "fast", "--members", "flux0375",
              "--logits-dir", str(tmp_path / "l"), "--out-dir", str(tmp_path / "r")])
    res = json.loads((tmp_path / "r" / "hand_pa_cc0__fast__1members__cached.json").read_text())
    assert res["backend"] == "tt (p150)" and res["mean_dice_fg"] == 1.0 and res["pixel_agreement"] == 1.0
    assert "sim_wall_s" not in res and "wall_s" in res
