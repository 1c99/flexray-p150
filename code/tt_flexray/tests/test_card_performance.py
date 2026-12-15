"""tools/card_performance.py: the per-family Dice summary covers every structure once and averages what is present."""
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("card_performance", REPO / "tools" / "card_performance.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

LABELS = ['skull', 'scapulae', 'clavicles', 'humeri', 'phalanges', 'metacarpals', 'carpals', 'radii', 'ulnae', 'tibiae',
          'femurs', 'patellae', 'fibulae', 'metatarsals', 'tarsals', 'toes'] + [f"rib_{i}" for i in range(1, 13)] + \
    ['sternum'] + [f"vertebra_c{i}" for i in range(1, 8)] + [f"vertebra_t{i}" for i in range(1, 13)] + \
    [f"vertebra_l{i}" for i in range(1, 6)] + ['hips', 'sacrum', 'kidneys', 'liver', 'spleen', 'lungs', 'heart']


def test_every_foreground_structure_is_in_exactly_one_family():
    assert len(LABELS) == 60
    seen = [lab for lab in LABELS for fam in cp.FAMILIES if cp.family_of(lab) == fam]
    assert sorted(seen) == sorted(LABELS)


def test_family_dice_is_the_mean_over_the_structures_present_and_skips_background():
    d = {"background": 0.5, "rib_1": 1.0, "rib_2": 0.8, "lungs": 0.9, "toes": 0.0}
    fam = cp.family_dice(d)
    assert fam["ribs"] == {"mean": 0.9, "min": 0.8, "n": 2}
    assert fam["lungs and heart"] == {"mean": 0.9, "min": 0.9, "n": 1}
    assert fam["leg, foot and pelvis bones"]["mean"] == 0.0
    assert "vertebrae" not in fam


def test_the_p150_section_needs_a_recorded_stage_run(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "P150", tmp_path)
    assert not cp.p150_on_record()
    (tmp_path / "stage_pcc").mkdir()
    assert not cp.p150_on_record(), "an empty directory is not a run"
    (tmp_path / "stage_pcc" / "chest_pa_cc0__flux0375__fast.json").write_text("{}")
    assert cp.p150_on_record()


def test_logits_comparison_counts_bitwise_equal_files_and_p150_only_files(tmp_path):
    import numpy as np
    spec = importlib.util.spec_from_file_location("p150_vs_ttsim", REPO / "tools" / "p150_vs_ttsim.py")
    vs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vs)
    a, b = tmp_path / "p150", tmp_path / "ttsim"
    for root in (a, b):
        (root / "chest_pa_cc0" / "tt_fast").mkdir(parents=True)
    x = np.arange(6, dtype=np.float32).reshape(1, 6)
    np.save(a / "chest_pa_cc0/tt_fast/flux000_logits.npy", x)
    np.save(b / "chest_pa_cc0/tt_fast/flux000_logits.npy", x)
    np.save(a / "chest_pa_cc0/tt_fast/flux025_logits.npy", x)
    np.save(b / "chest_pa_cc0/tt_fast/flux025_logits.npy", x + np.float32(1e-3))
    np.save(a / "chest_pa_cc0/tt_fast/flux050_logits.npy", x)
    res = vs.compare(a, b)
    assert (res["compared"], res["bitwise_equal"], res["p150_only"]) == (2, 1, 1)
    assert [r["bitwise_equal"] for r in res["rows"]] == [True, False, None]


def test_the_card_performance_block_is_the_generated_one():
    """Edit tools/card_performance.py, not the card: the card's numbers must come from the committed records."""
    import re
    text = (REPO / "tt-model.yaml").read_text()
    block = re.search(r"  performance: \|\n(.*?)\n  limitations:", text, re.S).group(1)
    assert block == "\n".join(("    " + line) if line else "" for line in cp.block().split("\n"))
