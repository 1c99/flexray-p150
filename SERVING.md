# Serving flexray-p150

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


## Host run (no container)

The smoke test compares with `chest_pa_cc0.reference.json`, which is not shipped. Fetch the pinned weights and write
it once with `make_goldens.py`, which also writes the per-stage tensors to `goldens/tensors/`. The reference holds
outputs of the CC-BY-NC-4.0 weights, so keep it local. Run the server in one shell and the smoke test in a second
one.

```bash
python code/scripts/fetch_weights.py
python code/scripts/make_goldens.py --samples chest_pa_cc0.jpg
FLEXRAY_BACKEND=cpu_fp32 python -m uvicorn --host 127.0.0.1 --port 8765 --lifespan on tt_flexray.server.app:app
python3 code/tt_flexray/server/smoke_test.py --url http://127.0.0.1:8765 --wait 600 --expect-backend cpu_fp32
```

With `FLEXRAY_BACKEND=tt` the lifespan opens the device and builds all five members before the server reports
ready; a startup failure exits non-zero, with no fallback to the CPU.

## Package, serve, smoke

```bash
tt-model package --container tt-model.yaml --out <build dir>
bash code/scripts/container_smoke.sh <build dir>/flexray-p150 --profile accurate
```

`container_smoke.sh` runs the same smoke test, so it needs the reference file above. It is checked with `bash -n` only;
it has not been run (no amd64 Docker here).

## HTTP contract

`POST /predict` with `{"image": "<base64 JPEG or PNG>", "threshold": 0.5, "return_probabilities": false}`.

| status | when |
|---|---|
| 200 | `labels`, `shape`, `threshold`, `members`, `pixels_per_label`, `masks` (uint8 `.npy`, base64), optional `probabilities` (float16 `.npy`, base64), `timing_ms` |
| 400 | not base64, empty, image under 16 x 16, threshold outside [0, 1] |
| 413 | body or image over the limit |
| 415 | not a decodable image |
| 500 | inference error or non-finite output |
| 503 | model not ready, or 4 requests already in flight |

Other routes: `GET /`, `/health`, `/v1/health`, `/info`, `/v1/models`.

## Environment

| variable | meaning | default |
|---|---|---|
| `FLEXRAY_BACKEND` | `tt` or `cpu_fp32` | `tt` |
| `FLEXRAY_PROFILE` | `fast` or `accurate` | `accurate` |
| `FLEXRAY_MEMBERS` | ensemble members | all five |
| `TT_WEIGHTS_REVISION` | must equal the pinned revision | pinned |
| `TT_MESH_SHAPE` | must be `1x1` | `1x1` |
