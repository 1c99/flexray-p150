"""TTNN FleXray UNet. The conv3d (`ops.Conv`, `blocking`), the fused InstanceNorm kernel and `compare` are
tt-med-common's (vendored under `tt_flexray._vendor`; the engine came from totalsegmentator-p150, Apache-2.0, same
author). The eval/logs paths their docstrings cite are in that repo.
"""
