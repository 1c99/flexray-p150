"""Python API: FleXray on a Tenstorrent device (backend "tt") or the fp32 CPU reference (backend "cpu_fp32").

    from tt_flexray.api import FleXray
    model = FleXray.from_pretrained()                  # FLEXRAY_BACKEND, FLEXRAY_PROFILE, FLEXRAY_MEMBERS
    out = model(open("radiograph.png", "rb").read())   # FleXrayOutput
    out.masks                                          # uint8 [61, 256, 256], one channel per label

Pre-processing, ensemble averaging and the threshold are the upstream fxr code (FleXraySegmenter.predict); the tt
backend swaps each member network for a TTMember. ttnn is imported only on the tt path.

With fast dispatch the tt backend captures the members as one metal trace at load (tt/trace.py) and every call
replays it; `model.info["execution"]` and `FleXrayOutput.execution` say which path ran. Under slow dispatch, with
FLEXRAY_TRACE=0, or when the capture fails, the members run untraced. A failed replay releases the trace, and that
call and every later one run untraced.
"""
from __future__ import annotations

import hashlib
import io
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from tt_flexray import config

BACKENDS = ("tt", "cpu_fp32")


class InputError(ValueError):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def prepare(raw: bytes):
    """Image file bytes -> a decoded PIL image; the upstream preprocessing runs inside predict."""
    from PIL import Image, UnidentifiedImageError
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError) as e:
        raise InputError(f"image: not a decodable image file ({e})", 415) from None
    if min(img.size) < 16:
        raise InputError(f"image: {img.size[0]} x {img.size[1]} pixels, need at least 16 x 16")
    return img


@dataclass
class FleXrayOutput:
    labels: List[str]
    masks: np.ndarray          # uint8 [C, 256, 256]
    probabilities: np.ndarray  # float32 [C, 256, 256]
    threshold: float
    members: List[str]
    timing_ms: Dict[str, float]
    execution: str = "untraced"   # "traced" (one trace replay of the members) or "untraced"

    def to_dict(self, return_probabilities: bool = False) -> dict:
        import base64
        d = {"labels": self.labels, "shape": list(self.masks.shape), "threshold": self.threshold,
             "members": self.members,
             "pixels_per_label": {lab: int(self.masks[i].sum()) for i, lab in enumerate(self.labels)},
             "masks": {"format": "npy-uint8-base64", "data": base64.b64encode(_npy(self.masks)).decode()},
             "timing_ms": self.timing_ms, "execution": self.execution}
        if return_probabilities:
            d["probabilities"] = {"format": "npy-float16-base64",
                                  "data": base64.b64encode(_npy(self.probabilities.astype(np.float16))).decode()}
        return d


def _npy(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


class FleXray:
    DEFAULT_REVISION = config.WEIGHTS_REVISION
    DEFAULT_MEMBERS = config.MEMBERS

    def __init__(self, segmenter, backend: str, profile: Optional[str], members: Sequence[str], device=None,
                 boot_ms: float = 0.0):
        self.segmenter, self.backend, self.profile, self.members = segmenter, backend, profile, list(members)
        self._device, self.boot_ms = device, boot_ms
        self._trace = self._traced_segmenter = None
        self.execution = {"path": "untraced",
                          "reason": "trace not captured" if backend == "tt" else f"{backend} backend"}

    @classmethod
    def from_pretrained(cls, backend: Optional[str] = None, profile: Optional[str] = None,
                        members: Optional[Sequence[str]] = None, revision: Optional[str] = None,
                        trace: Optional[bool] = None) -> "FleXray":
        """trace (default: FLEXRAY_TRACE, else on) captures the tt members as one trace when fast dispatch allows."""
        from tt_flexray.tt.profiles import DEFAULT_PROFILE, PROFILES
        t0 = time.perf_counter()
        backend = backend or os.environ.get("FLEXRAY_BACKEND", "tt")
        if backend not in BACKENDS:
            raise ValueError(f"backend {backend!r}, expected one of {BACKENDS}")
        members = list(members or os.environ.get("FLEXRAY_MEMBERS", ",".join(config.MEMBERS)).split(","))
        unknown = set(members) - set(config.MEMBERS)
        if unknown:
            raise ValueError(f"unknown members {sorted(unknown)}; known {config.MEMBERS}")
        revision = revision or os.environ.get("TT_MODEL_WEIGHTS_REVISION") or os.environ.get("TT_WEIGHTS_REVISION") \
            or cls.DEFAULT_REVISION
        if revision != config.WEIGHTS_REVISION:
            raise ValueError(f"weights revision {revision} is not the pinned {config.WEIGHTS_REVISION}")
        _ensure_weights(members)
        from tt_flexray.reference.members import load_segmenter, with_models
        seg = load_segmenter(members)
        device = None
        if backend == "tt":
            profile = profile or os.environ.get("FLEXRAY_PROFILE", DEFAULT_PROFILE)
            import ttnn
            from tt_flexray.tt.member import TTMember
            from tt_flexray.tt.trace import DEFAULT_TRACE_REGION_SIZE
            region = DEFAULT_TRACE_REGION_SIZE if fast_dispatch() else 0
            device = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=region)
            seg = with_models(seg, [TTMember(device, m, PROFILES[profile]) for m in seg.models])
        else:
            profile = None
        model = cls(seg, backend, profile, members, device)
        if trace is None:
            trace = os.environ.get("FLEXRAY_TRACE", "1") != "0"
        if backend == "tt" and not trace:
            model.execution["reason"] = "trace off (FLEXRAY_TRACE=0)"
        elif backend == "tt":
            model.capture_trace()
        model.boot_ms = round((time.perf_counter() - t0) * 1000, 3)
        return model

    def capture_trace(self) -> bool:
        """Warm the untraced members (compile, weight layout), then capture them as one trace. False, with the reason
        in info["execution"], when there is no trace: cpu backend, slow dispatch, or a capture that raised."""
        if self._trace is not None:
            return True
        if self.backend != "tt":
            return False
        if not fast_dispatch():
            self.execution["reason"] = "slow dispatch (TT_METAL_SLOW_DISPATCH_MODE): trace capture needs fast dispatch"
            return False
        import torch
        from PIL import Image

        from tt_flexray.reference.members import with_models
        from tt_flexray.tt.trace import TracedEnsemble, replayed_members
        warm = Image.linear_gradient("L")
        ens = None
        try:
            with torch.inference_mode():
                self.segmenter.predict(warm)
                x = self.segmenter.preprocess(warm)
            ens = TracedEnsemble([m.net for m in self.segmenter.models])
            ens.capture(x)
            traced = with_models(self.segmenter, replayed_members(ens))
        except Exception as e:  # noqa: BLE001 -- no trace: the untraced members serve, and info says why
            if ens is not None:
                ens.close()
            self.execution["reason"] = f"trace capture failed: {type(e).__name__}: {e}"
            return False
        self._use_trace(ens, traced)
        return True

    def _use_trace(self, ens, traced_segmenter) -> None:
        self._trace, self._traced_segmenter = ens, traced_segmenter
        self.execution = {"path": "traced", "reason": "fast dispatch: the members replay as one metal trace"}

    def _drop_trace(self, reason: str) -> None:
        if self._trace is not None:
            self._trace.close()
        self._trace = self._traced_segmenter = None
        self.execution = {"path": "untraced", "reason": reason}

    @property
    def info(self) -> dict:
        from tt_flexray.tt.profiles import PROFILES
        return {"backend": self.backend, "profile": self.profile,
                "precision": PROFILES[self.profile].__dict__ if self.profile else "fp32",
                "weights": {"repo": config.WEIGHTS_REPO, "revision": config.WEIGHTS_REVISION,
                            "license": config.WEIGHTS_LICENSE, "members": self.members,
                            "sha256": {m: config.MODEL_SHA256[m] for m in self.members}},
                "device": "p150" if self.backend == "tt" else "cpu", "boot_ms": self.boot_ms,
                "execution": dict(self.execution)}

    def __call__(self, image, threshold: float = 0.5) -> FleXrayOutput:
        import torch
        from tt_flexray.tt.trace import TraceReplayError
        if isinstance(image, (bytes, bytearray)):
            image = prepare(bytes(image))
        t0 = time.perf_counter()
        path = self.execution["path"]
        with torch.inference_mode():
            try:
                pred = (self._traced_segmenter or self.segmenter).predict(image, threshold=threshold)
            except TraceReplayError as e:
                self._drop_trace(f"{e}; untraced since")
                path = "untraced"
                pred = self.segmenter.predict(image, threshold=threshold)
        probs = pred.probabilities[0].float().numpy()
        if not np.isfinite(probs).all():
            raise FloatingPointError("non-finite probabilities")
        return FleXrayOutput(labels=list(self.segmenter.label_names), masks=pred.masks[0].numpy().astype(np.uint8),
                             probabilities=probs, threshold=threshold, members=self.members,
                             timing_ms={"predict": round((time.perf_counter() - t0) * 1000, 3)}, execution=path)

    def close(self) -> None:
        if self._trace is not None:
            self._drop_trace("closed")
        if self._device is not None:
            import ttnn
            ttnn.close_device(self._device)
            self._device = None

    def __enter__(self) -> "FleXray":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _ensure_weights(members: Sequence[str]) -> None:
    root = config.weights_dir()
    missing = [m for m in members if not (root / "members" / m / "model.safetensors").is_file()]
    if missing:
        from huggingface_hub import hf_hub_download
        for m in missing:
            for f in config.MEMBER_FILES:
                hf_hub_download(config.WEIGHTS_REPO, f"members/{m}/{f}", revision=config.WEIGHTS_REVISION,
                                local_dir=root)
    for m in members:
        config.member_dir(m)


def fast_dispatch() -> bool:
    return not os.environ.get("TT_METAL_SLOW_DISPATCH_MODE")


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()
