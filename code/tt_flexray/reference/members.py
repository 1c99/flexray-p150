"""Upstream fxr members and segmenter, loaded from the pinned local bundles (sha256-checked)."""
from typing import Sequence

import torch
from fxr.inference import FleXraySegmenter

from tt_flexray import config


def load_segmenter(members: Sequence[str] = config.MEMBERS, models=None) -> FleXraySegmenter:
    """Upstream segmenter over the given members on CPU fp32. models replaces the networks (TT members) while
    labels, preprocessing and probability mode stay those of the pinned bundles."""
    seg = FleXraySegmenter.from_pretrained([str(config.member_dir(m)) for m in members], device="cpu")
    if models is not None:
        assert len(models) == len(members)
        seg = with_models(seg, models)
    return seg


def with_models(seg: FleXraySegmenter, models) -> FleXraySegmenter:
    """seg with its member networks replaced; labels, preprocessing and probability mode stay seg's."""
    assert len(models) == len(seg.models)
    return FleXraySegmenter(list(models), label_names=seg.label_names, preprocessing=seg.preprocessing,
                            probability_mode=seg.probability_mode, repo_id=seg.repo_id)


def load_member(member: str) -> torch.nn.Module:
    return load_segmenter([member]).model.eval()
