# Scripts

| script | purpose | needs a device |
|---|---|---|
| `fetch_weights.py` | download the pinned members (CC-BY-NC-4.0) and check every sha256 | no |
| `fetch_samples.sh` | check the shipped CC0 samples' sha256 (nothing to download: every sample ships) | no |
| `make_goldens.py` | fp32 CPU goldens per sample and member, `<sample>.reference.json` | no |
| `op_inventory.py` | op counts and GFLOP of one member at 256 x 256 | no |
| `eval_montgomery.py` | lung Dice of the fp32 ensemble on the Montgomery County CXR set (fetched locally, not shipped) | no |
| `stage_pcc.py` | one member on the device vs its goldens, per stage; also saves the device logits | yes (ttsim) |
| `freeze_gates.py` | freeze per-stage gates from the committed device runs | no |
| `e2e_dice.py` | per-structure Dice of TT vs fp32 masks for an ensemble; `--live` runs the upstream segmenter with TT members | `--live` only |
| `bench.py` | stage breakdown of warm calls (pre, predict, total); `--host-only` on CPU; `--speed-table` the card's speed rows (trace replay, model call, served) | tt mode only |
| `profile_summary.py` | op table from `eval/op_inventory.json` | no |
| `make_demo.py` | overlay PNG of the shipped sample into `media/` | tt mode only |
| `container_smoke.sh` | serve one profile of a built package and run the smoke test | yes (built image) |
| `log_digest.sh` | commit-sized digest of a sim log | no |
