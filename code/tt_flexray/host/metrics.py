"""Mask agreement."""
from typing import Dict, Sequence

import torch


def dice(a: torch.Tensor, b: torch.Tensor) -> float:
    """Dice of two boolean masks; 1.0 when both are empty."""
    a, b = a.bool(), b.bool()
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int((a & b).sum()) / s


def per_label_dice(got: torch.Tensor, ref: torch.Tensor, labels: Sequence[str]) -> Dict[str, float]:
    """[C, H, W] boolean masks -> {label: Dice} over the labels present in either mask."""
    return {lab: dice(got[i], ref[i]) for i, lab in enumerate(labels) if bool(got[i].any() or ref[i].any())}
