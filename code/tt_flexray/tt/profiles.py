"""Precision profiles. One table; every precision knob the TT network reads lives here.

Both profiles keep bf16 activations and bf16 conv weights between ops (ttsim conv3d supports bf16 only; see
totalsegmentator-p150 tt/profiles.py). InstanceNorm always runs as the fused generic_op (HiFi4, fp32 DEST); its
norm_dtype is the L1 format of gamma, beta, scale and shift. The bilinear upsample is two matmuls whose
interpolation matrices are stored in upsample_dtype.

The first encoder block (enc0) has its own fidelity: it is the one conv block that sees the raw image as the
(hi, lo) pair. At HiFi2 there, `fast` failed the frozen stage gates on the held-out hand sample (flux000 enc5, enc6,
dec0, dec1, dec4; flux050 enc6) and turned on one toes pixel; HiFi4 in enc0 alone clears all of it, with the 5-member
trace at 85.51 against 85.49 ms p50 on the p150a
(tools/precision_sweep.py, packaging/evidence/p150/wavefive-r7-9700x/precision/sweep3.json).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    input_block_fidelity: str   # the convs of enc0, the block that reads the image
    conv_fidelity: str          # every other 3x3 and 1x1 conv (conv3d, D = 1)
    head_fidelity: str          # 1x1 seg head, 61 channels
    upsample_fidelity: str      # the two interpolation matmuls
    upsample_dtype: str         # dtype of the interpolation matrices and the matmul inputs
    fp32_dest_acc: bool
    norm_dtype: str
    split_input: bool = True    # image as bf16 (hi, lo) channel pair (tt/layout.py); free: the input pads to 32 anyway


PROFILES = {
    "fast": Profile("fast", input_block_fidelity="HiFi4", conv_fidelity="HiFi2", head_fidelity="HiFi2",
                    upsample_fidelity="HiFi2", upsample_dtype="bfloat16", fp32_dest_acc=True, norm_dtype="bfloat16"),
    "accurate": Profile("accurate", input_block_fidelity="HiFi4", conv_fidelity="HiFi4", head_fidelity="HiFi4",
                        upsample_fidelity="HiFi4", upsample_dtype="float32", fp32_dest_acc=True, norm_dtype="float32"),
}
DEFAULT_PROFILE = "accurate"
