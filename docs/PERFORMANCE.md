# FleXray on Tenstorrent p150a: performance

Measured on 2026-12-10 on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`).
Each cell is read from the evidence file named under its table. The speed table JSON files are unchanged since v0.1.0.

Warm, batch 1, the chest sample (`chest_pa_cc0.jpg`), all 5 members, 1 command queue, fast dispatch with worker
dispatch (11 x 10 grid). p50 and p90 over N calls after 3 warm-up calls. The trace row replays the 5 member
UNets captured as one metal trace (`code/tt_flexray/tt/trace.py`).

## p50

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Device trace replay, 5 member UNets, input and logits on the device (N=20) | 85.5 | 94.2 | ms |
| Python `model(jpeg_bytes)` call, members traced (N=20) | 153.8 | 164.6 | ms |
| Python `model(jpeg_bytes)` call, members untraced (N=20) | 228.8 | 234.1 | ms |
| Served `POST /predict`, members traced, client wall (N=20) | 167.6 | 176.2 | ms |

Source: [`speed_table.accurate.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed_table.accurate.json), [`speed_table.fast.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed_table.fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/flexray-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## p90

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Device trace replay, 5 member UNets (N=20) | 85.5 | 94.2 | ms |
| Python `model(jpeg_bytes)` call, members traced (N=20) | 155.5 | 166.7 | ms |
| Python `model(jpeg_bytes)` call, members untraced (N=20) | 234.2 | 241.5 | ms |
| Served `POST /predict`, members traced, client wall (N=20) | 170.7 | 180.7 | ms |

Source: [`speed_table.accurate.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed_table.accurate.json), [`speed_table.fast.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed_table.fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/flexray-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Notes

- `code/scripts/bench.py --speed-table` measures one profile and `packaging/speed_table.py` writes the rows. The host load average at the start of each run is in the evidence file (`config.host_loadavg_1_5_15`).
- The Python API and the server capture the member trace at load when fast dispatch is available and replay it on every call. `/info.execution` and each response's `execution` name the path that ran. Traced outputs equal untraced outputs bit for bit on the 2 shipped images (`api_trace_equal.*.json`, `trace_equal.*.json`; these records are in the [v0.1.0 tag](https://github.com/1c99/flexray-p150/tree/v0.1.0/packaging/evidence/p150/wavefive-r7-9700x), not in later releases).
- Both profiles keep bf16 activations and bf16 conv weights with fp32 accumulation. `fast` runs HiFi2 convs except in the first encoder block (enc0, HiFi4) and bf16 upsample matrices; `accurate` (the default) runs HiFi4 convs and fp32 upsample matrices. The table lives in `code/tt_flexray/tt/profiles.py`.
