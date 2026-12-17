"""FleXray adapter of cleanroom_v2.py: the live e2e runs of scripts/e2e_dice.py, with its gated metrics.

Each split is one shipped radiograph through the upstream FleXraySegmenter over the 5 pinned members (preprocessing,
sigmoid per member, mean over members). ref_fp32 is the upstream segmenter on CPU; ref_bf16 is the same segmenter
with every member network after `.to(torch.bfloat16)`, fed bfloat16 input, output cast back to float32. The device
swaps in TTMember networks, as `e2e_dice.py --live` does. gate is chest_pa_cc0 (the gates' split), heldout is
hand_pa_cc0."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from tt_flexray import config
from tt_flexray._vendor.tt_med_common import gates_v2, refmanifest  # noqa: F401  (used by cleanroom_v2.py)
from tt_flexray.host.metrics import per_label_dice
from tt_flexray.reference.members import load_segmenter, with_models

PORT = "flexray-p150"
PROFILES = ("fast", "accurate")
SPLITS = ("gate", "heldout")
SAMPLE_OF = {"gate": "chest_pa_cc0", "heldout": "hand_pa_cc0"}
METRICS = {s: ("mean_dice_fg", "pixel_agreement") for s in SPLITS}
SAMPLES = Path(__file__).resolve().parents[1] / "tt_flexray" / "samples"
THRESHOLD = 0.5


@dataclass(frozen=True)
class Split:
    name: str
    names: tuple[str, ...]
    path: Path | None
    labels: tuple[str, ...]

    def describe(self) -> dict:
        return {"n": 1, "sample": self.names[0], "members": list(config.MEMBERS),
                "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()}


@lru_cache(maxsize=None)
def _labels() -> tuple[str, ...]:
    return tuple(load_segmenter([config.FLAGSHIP]).label_names)


def load_split(split: str) -> Split:
    return Split(split, (SAMPLE_OF[split],), SAMPLES / f"{SAMPLE_OF[split]}.jpg", _labels())


class _Bf16(torch.nn.Module):
    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net.to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.to(torch.bfloat16)).float()


def _probs(seg, s: Split) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        return {"probs": torch.as_tensor(seg.predict(s.path).probabilities).float()}


def reference(dtype: torch.dtype):
    seg = load_segmenter(config.MEMBERS)
    if dtype == torch.bfloat16:
        seg = with_models(seg, [_Bf16(m.eval()) for m in seg.models])
    return lambda s: _probs(seg, s)


@contextmanager
def device(profile: str):
    import ttnn

    from tt_flexray.tt.member import TTMember
    from tt_flexray.tt.profiles import PROFILES as TT_PROFILES

    seg = load_segmenter(config.MEMBERS)
    d = ttnn.open_device(device_id=0, l1_small_size=32768)
    try:
        tt_seg = with_models(seg, [TTMember(d, m, TT_PROFILES[profile]) for m in seg.models])
        yield lambda s: _probs(tt_seg, s)
    finally:
        ttnn.close_device(d)


def metrics(out: dict, ref: dict, s: Split) -> dict[str, float]:
    """mean_dice_fg and pixel_agreement of e2e_dice.summarize, of `out` against ref_fp32 masks (threshold 0.5)."""
    got, want = out["probs"][0] >= THRESHOLD, ref["probs"][0] >= THRESHOLD
    d = per_label_dice(got, want, s.labels)
    fg = {k: v for k, v in d.items() if k != "background"}
    return {"mean_dice_fg": float(np.mean(list(fg.values()))) if fg else 1.0,
            "pixel_agreement": float((got == want).float().mean())}


def synthetic_split(split: str) -> Split:
    return Split(split, ("x",), None, ("background", "a", "b"))


def synthetic_outputs(split: str) -> dict[str, torch.Tensor]:
    return {"probs": torch.rand(1, 3, 8, 8, generator=torch.Generator().manual_seed(0))}
