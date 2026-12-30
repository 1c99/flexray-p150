# Changelog

All notable changes to flexray-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.4] - 2026-12-31

### Fixed

- `docs/ACCURACY.md` said `heldout` was kept out of every choice. The hand sample (`heldout`) was also used to choose
  the `fast` precision; `docs/ACCURACY.md`, the README and the model card now say so. No number and no verdict changed.
- `PYTHON.md`, `code/PYTHON.md` and `docs/PERFORMANCE.md` named trace-equality records that this release does not ship;
  they now point to the v0.1.0 tag. The speed numbers carry their date (2026-12-10).
- `SERVING.md`: the smoke test needs the weights and `code/scripts/make_goldens.py` first.
- `NOTICE` said the `.reference.json` files are next to the samples. They are not in this release.
- The model card's quickstart downloaded its sample radiograph from a Hugging Face repository that is not public. It now
  uses the file of this tag on GitHub.

### Changed

- `__version__` is 0.2.4, equal to the release tag. Two files under `code/` change: `tt_flexray/__init__.py` and
  `PYTHON.md`.
- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- Docs wording only: the machine the numbers were measured on is now called "the test PC". No code, number or link changed.

## [0.2.3] - 2026-12-25

### Fixed

- The package list of the Hugging Face image resolves to CPU torch again. `runtime.packages` in `tt-model.yaml` names
  upstream FleXray by the archive URL of the same commit (`064c8906`) instead of `git+https`. FleXray's
  `[tool.uv.sources]` sends torch and torchvision to the CUDA 12.6 index on Linux, and uv applied that to the git
  requirement despite the `torch==2.11.0` pin, so the image got a CUDA torch and failed its `verify` check. Checked by
  resolving the package list for Linux x86_64 with uv (torch 2.11.0+cpu, torchvision 0.26.0+cpu); no image has been
  built with this change yet.

## [0.2.2] - 2026-12-20

### Changed

- conv3d, its blocking, `compare` and the fused InstanceNorm with its kernels now come from tt-med-common 0.4.0
  (vendored under `code/tt_flexray/_vendor/`); `tt/ops.Conv` is the shared engine's conv3d with D = 1. The sha256 of
  every device output of both profiles is the same before and after on the p150a (`tools/bitcheck.py` of
  tt-med-common, recorded on the change before its commit; the records are in the development repository).
  tt-med-common 0.4.1's swept conv3d blocks give no gain on this network's 2D convs, so the port stays on 0.4.0.
- `tt-model.yaml` pins `torch==2.11.0` (CPU wheel) in `runtime.packages` and checks it in `verify`, as the test PC's
  reference environment and tt-metal `18b718f8` do.
- CI installs `torch==2.11.0` and `torchvision==0.26.0` (CPU wheels), the versions of the test PC's reference
  environment and tt-metal `18b718f8`, instead of the newest wheels.

### Fixed

- Model card `related`: it links every other 1c99 package published on the Hugging Face Hub (`gr00t-h-p150`,
  `cosmos-h-dreams-p150`, `nnunet-resenc-p150`, `rad-dino-p150`, `midnight-p150`, `totalsegmentator-p150` and
  `fast-foundationstereo-p150`) and no unpublished one.

## [0.2.1] - 2026-12-17

### Removed

- Not listed in the 0.2.0 entry: 0.2.0 stopped shipping the development evidence of 0.1.0 under `packaging/evidence/`
  (device test logs, per-stage and end-to-end PCC records, gate checks, served smoke tests, earlier runs). The release
  ships the speed files its docs read and the accuracy check v2 evidence.

### Fixed

- NOTICE names the vendored tt-med-common (`code/tt_flexray/_vendor/tt_med_common`).
- README and model card: they said `docs/PERFORMANCE.md` gives every speed row with its N, p90 and evidence file,
  which not every page does; they now say it gives every speed row and how it was measured.

## [0.2.0] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the test PC
  evidence, the baseline for the 15% regression check.
- Accuracy check v2 results from the test PC's p150a: every row with its numbers in
  [docs/ACCURACY.md](docs/ACCURACY.md), the evidence in `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/` and
  the reference manifest `eval/v2/reference_manifest.v2.json`.

### Changed

- The README's Validation section is now an Accuracy section, and `docs/VALIDATION.md` points to `docs/ACCURACY.md`.
- `code/scripts/container_smoke.sh` rewritten, with a host test.

## [0.1.0] - 2026-12-15

### Added

- First public release of FleXray on Tenstorrent p150a.
- The TTNN port for one Tenstorrent p150a (`tt` backend) and the fp32 CPU reference (`cpu_fp32` backend), in
  the `fast` and `accurate` precision profiles.
- The Python API ([PYTHON.md](PYTHON.md)) and the FastAPI server ([SERVING.md](SERVING.md)).
- Speed on the p150a, read from the committed evidence ([docs/PERFORMANCE.md](docs/PERFORMANCE.md)), and the
  validation status ([docs/VALIDATION.md](docs/VALIDATION.md)): accuracy validation in progress, results in v0.2.
- `LICENSE` (Apache-2.0), `NOTICE`, `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow that runs ruff and the
  host tests.
