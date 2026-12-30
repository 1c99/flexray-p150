# Python API: FleXray on Blackhole

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


Use this API from Python code. The HTTP server calls it, so `POST /predict` returns what `model(...)` returns
plus request timings.

## Install

On top of an environment that already has `ttnn` (a tt-metal `python_env` at `v0.81.0-rc1`, `18b718f8`, or the
tt-model container), from the repository root:

```bash
pip install -e .                        # the Python API (installs upstream flexray at 064c8906)
pip install -e ".[server,test]"         # + the HTTP server and the tests
```

Without `ttnn`, only the `cpu_fp32` backend runs.

## Quickstart

```python
from tt_flexray.api import FleXray

model = FleXray.from_pretrained()          # backend from FLEXRAY_BACKEND (default tt), profile from FLEXRAY_PROFILE
out = model(open("code/tt_flexray/samples/chest_pa_cc0.jpg", "rb").read())
print({lab: int(out.masks[i].sum()) for i, lab in enumerate(out.labels) if out.masks[i].any()})
model.close()
```

| argument / env | values | default |
|---|---|---|
| `backend` / `FLEXRAY_BACKEND` | `tt`, `cpu_fp32` | `tt` |
| `profile` / `FLEXRAY_PROFILE` | `fast`, `accurate` | `accurate` |
| `members` / `FLEXRAY_MEMBERS` | comma list of `flux0375`, `flux000`, `flux025`, `flux050`, `flux075` | all five |
| `trace` / `FLEXRAY_TRACE` | `tt` only: capture the members as one metal trace at load and replay it per call (`0` turns it off) | on |
| `FLEXRAY_WEIGHTS_DIR` | local bundle root | `~/.cache/tt_flexray/<revision>` |

`out.masks` is uint8 `[61, 256, 256]` on the padded-square 256 x 256 canvas of the upstream preprocessing,
`out.probabilities` float32 of the same shape (mean of the member sigmoids), `out.labels` the 61 names.
`out.execution` is `traced` or `untraced`; `model.info["execution"]` gives the path and the reason. The trace needs
fast dispatch: under `TT_METAL_SLOW_DISPATCH_MODE`, or when the capture fails, the members run untraced, and a
failed replay switches the model to the untraced members for that call and every later one. Traced and untraced
calls gave the same masks and probabilities bit for bit on the p150a for the 2 shipped images with all 5 members, in
each profile (`code/tt_flexray/tests/test_trace_api_device.py`; records `api_trace_equal.*.json` in the
[v0.1.0 tag](https://github.com/1c99/flexray-p150/tree/v0.1.0/packaging/evidence/p150/wavefive-r7-9700x)).
The API is single-threaded: call one model from one thread at a time. The server serialises its calls under one lock.

The weights are CC-BY-NC-4.0: research use only, non-commercial.
