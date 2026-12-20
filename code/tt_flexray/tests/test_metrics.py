
import torch

from tt_flexray.host.metrics import dice, per_label_dice
from tt_flexray._vendor.tt_med_common.unet.compare import metrics


def test_dice_counts_overlap_and_treats_two_empty_masks_as_agreement():
    a = torch.zeros(4, 4, dtype=torch.bool)
    b = a.clone()
    assert dice(a, b) == 1.0
    a[0, :2] = True
    b[0, 1:3] = True
    assert dice(a, b) == 0.5
    assert dice(a, torch.zeros_like(a)) == 0.0


def test_per_label_dice_skips_labels_empty_in_both():
    ref = torch.zeros(3, 4, 4, dtype=torch.bool)
    got = ref.clone()
    ref[1, 0, 0] = got[1, 0, 0] = True
    got[2, 1, 1] = True
    assert per_label_dice(got, ref, ["a", "b", "c"]) == {"b": 1.0, "c": 0.0}


def test_metrics_flag_nan_output_as_failing():
    ref = torch.randn(100)
    got = ref.clone()
    got[3] = float("nan")
    m = metrics(got, ref)
    assert not (m["pcc"] >= 0.99) and not (m["nrmse"] <= 1.0)
