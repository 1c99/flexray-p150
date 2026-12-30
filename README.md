**Research use only. Not a medical device. Not for diagnosis or treatment.**

**Weights: CC BY-NC 4.0. Non-commercial research use only.**

# FleXray on Tenstorrent p150a

FleXray X-ray anatomy segmentation running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/flexray-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/flexray-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Segments one grayscale radiograph (JPEG or PNG) into 61 binary masks on a 256 x 256 canvas: 60 structures (bones, ribs and vertebrae by level, lungs, heart, liver, spleen, kidneys) plus background, with per-structure pixel counts.
- Runs the 5-member ensemble as upstream: the mean of the member probabilities at threshold 0.5. The preprocessing, the ensemble mean and the threshold are the upstream FleXray code.
- Runs every member UNet on the p150a (`tt`), captured as one metal trace, or on any CPU in fp32 (`cpu_fp32`), in two precision profiles: `accurate` (the default, HiFi4) and `fast` (HiFi2 except the first encoder block).
- Serves `POST /predict`, `GET /health` and `GET /info` with FastAPI.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Device trace replay, 5 member UNets (p50, N=20) | 85.5 | 94.2 | ms |
| Python `model(jpeg_bytes)` call (p50, N=20) | 153.8 | 164.6 | ms |
| Served `POST /predict`, client wall (p50, N=20) | 167.6 | 176.2 | ms |

Source: [`speed_table.accurate.json`](packaging/evidence/p150/wavefive-r7-9700x/speed_table.accurate.json), [`speed_table.fast.json`](packaging/evidence/p150/wavefive-r7-9700x/speed_table.fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/flexray-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on 2026-12-10 on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a** (it runs; accuracy is in [Accuracy](#accuracy)).

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/flexray-p150
cd flexray-p150
pip install -e ".[server]"
```

**Run.**

```python
from tt_flexray import FleXray

with FleXray.from_pretrained(backend="cpu_fp32") as model:   # backend="tt" on a p150a
    out = model(open("code/tt_flexray/samples/chest_pa_cc0.jpg", "rb").read())
print({lab: int(out.masks[i].sum()) for i, lab in enumerate(out.labels) if out.masks[i].any()})
```

**Serve.**

```bash
python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_flexray.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Accuracy

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

Accuracy check v2 compares each p150a output with the fp32 output of the same model on a CPU.
The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

| profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 4 | 4 | 0 | 0 | 0 | 0 |
| `fast` | 4 | 4 | 0 | 0 | 0 | 0 |

Port verdict: **PASS** (no row failed, and at least one passed). Scored on 2026-12-15 on the test PC's p150a, code at `859ca8d`.

The speed numbers above come from separate runs, not from this check. Commit hashes on this page (for example `859ca8d`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

Every row with its numbers: [docs/ACCURACY.md](docs/ACCURACY.md). Evidence: [`cleanroom-v2/results.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json), [`eval/v2/reference_manifest.v2.json`](eval/v2/reference_manifest.v2.json) (reference manifest).

## Limitations

- Non-commercial research use only: the weights are CC-BY-NC-4.0.
- Grayscale radiographs are the intended input. Output masks are on the 256 x 256 padded canvas, not mapped back to the input size.
- Batch 1, one image per request, one chip. Test-time augmentation (upstream `tta_samples > 1`) is not exposed.
- No labelled dataset was run on the device. Accuracy against ground truth is the upstream model's.
- The hand sample (the `heldout` split) was used to choose the `fast` precision, so the `fast` `heldout` rows are
  not an untouched held-out check.
- The amd64 container image was never built, and `code/scripts/container_smoke.sh` was only syntax-checked.

## Citation

Cite the FleXray paper: V. I. Butoi et al., [arXiv:2609.26756](https://arxiv.org/abs/2609.26756).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code downloads
  [VictorButoi/flexray](https://huggingface.co/VictorButoi/flexray) at commit
  `6b63ddf09cfdff99aea494e3738cf243a4e22cdb` from Hugging Face the first time it runs.
- **Upstream terms.** The FleXray weights are released under
  [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) ([model card](https://huggingface.co/VictorButoi/flexray)):
  non-commercial use only. Your use of the weights, and of outputs made with them, is governed by those terms; the
  Apache-2.0 licence of this repository's code does not extend to them. The upstream
  [FleXray](https://github.com/VictorButoi/FleXray) package, installed as a dependency, is MIT.
- **Download.** The repository is not gated, so no token is required. If you prefer an authenticated download, or
  your network requires one, log in with your own account first:

  ```bash
  pip install -U "huggingface_hub[cli]"
  hf auth login          # your own Hugging Face token
  hf download VictorButoi/flexray --revision 6b63ddf09cfdff99aea494e3738cf243a4e22cdb
  ```

- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The two sample radiographs are Wikimedia Commons images by Mikael Häggström, CC0 1.0. See
  [NOTICE](NOTICE) and `code/tt_flexray/samples/README.md`.
