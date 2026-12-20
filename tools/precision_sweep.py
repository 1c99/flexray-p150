"""Localise device error: run all 5 members on both samples under precision variants and score each variant against
the frozen stage gates, the frozen e2e gates and the held-out toes pixel. On the device (p150), one process.

A variant is a base profile plus per-op overrides on named blocks (enc0..enc6, dec0..dec5, head):
  conv=<fidelity>   conv3d math fidelity of every conv in those blocks
  ups=accurate      the decoder upsample of those blocks in fp32 matrices at HiFi4
  norm=float32      InstanceNorm gamma/beta/scale/shift in fp32
  w=float32         conv3d on fp32 operands (input typecast to fp32, fp32 weights and bias), output cast to bf16
  w=split           as w=float32 plus the fp32 operand split (W_hi + W_lo)
norm, ups and w skip the head unless it is named.

python tools/precision_sweep.py --variants fast fast+conv=HiFi4@dec0,dec1 --out eval/scratch/sweep.json [--time]
"""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
TENSORS = REPO / "goldens" / "tensors"
SAMPLES = ("chest_pa_cc0", "hand_pa_cc0")
BLOCKS = [f"enc{i}" for i in range(7)] + [f"dec{i}" for i in range(6)] + ["head"]


def parse_variant(spec: str):
    """'fast+conv=HiFi4@dec0,dec1+norm=float32@all' -> ('fast', [('conv', 'HiFi4', {'dec0', 'dec1'}), ...])."""
    base, *mods = spec.split("+")
    out = []
    for m in mods:
        knob, rest = m.split("=", 1)
        value, _, where = rest.partition("@")
        blocks = set(BLOCKS) if where in ("", "all") else set(where.split(","))
        assert blocks <= set(BLOCKS), blocks - set(BLOCKS)
        out.append((knob, value, blocks))
    return base, out


class Fp32Conv:
    """A tt.ops.Conv run on fp32 operands. The input is bf16-exact, so the gain is the weight and bias precision."""

    def __init__(self, conv, bias, split: bool):
        import ttnn
        from tt_flexray._vendor.tt_med_common.unet.blocking import ALIGN, conv3d_blocking
        self.c, self.split, self.ttnn = conv, split, ttnn
        self.bias = None if bias is None else ttnn.from_torch(
            bias.float().reshape(1, -1), device=conv.device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        self.blocking, self.prepared, self.align = conv3d_blocking, {}, ALIGN

    def __call__(self, x):
        ttnn, c = self.ttnn, self.c
        n, d, h, w, ch = x.shape
        cin_b, cout_b, t_b, h_b, w_b = self.blocking(c.cin, c.cout, c.kernel, (d, h, w))
        kv = c.kernel[0] * c.kernel[1] * c.kernel[2]
        cap = 216 // (4 if self.split else 2)
        while cin_b > self.align and (kv * cin_b // self.align) * (cout_b // self.align) > cap:
            cin_b = max(b for b in range(self.align, cin_b, self.align) if c.cin % b == 0)
        if cin_b not in self.prepared:
            hi = c._w_host
            ws = [hi] if not self.split else [hi.bfloat16().float(), hi - hi.bfloat16().float()]
            self.prepared[cin_b] = [ttnn.experimental.prepare_conv3d_weights(
                weight_tensor=ttnn.from_torch(wt.contiguous(), dtype=ttnn.float32), groups=1, C_in_block=cin_b,
                alignment=self.align, device=c.device) for wt in ws]
        ws = self.prepared[cin_b]
        cfg = ttnn.Conv3dConfig(weights_dtype=ttnn.float32, output_layout=ttnn.ROW_MAJOR_LAYOUT, T_out_block=t_b,
                                H_out_block=h_b, W_out_block=w_b, C_in_block=cin_b, C_out_block=cout_b,
                                compute_with_storage_grid_size=c.device.compute_with_storage_grid_size(),
                                enable_fp32_operand_split=self.split)
        t = ttnn.to_layout(ttnn.reshape(x, (1, 1, h * w, ch)), ttnn.TILE_LAYOUT)
        t32 = ttnn.typecast(t, ttnn.float32)
        ttnn.deallocate(t)
        xr = ttnn.reshape(ttnn.to_layout(t32, ttnn.ROW_MAJOR_LAYOUT), (1, 1, h, w, ch))
        ttnn.deallocate(t32)
        y = ttnn.experimental.conv3d(
            input_tensor=xr, weight_tensor=ws[0], device=c.device, bias_tensor=self.bias, dtype=ttnn.float32,
            output_channels=c.cout, kernel_size=c.kernel, stride=(1, 1, 1), padding=c.padding, config=cfg,
            compute_kernel_config=c.kcfg, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            weight_lo_tensor=ws[1] if self.split else None)
        ttnn.deallocate(xr)
        _, d_o, h_o, w_o, c_o = y.shape
        yt = ttnn.to_layout(ttnn.reshape(y, (1, 1, d_o * h_o * w_o, c_o)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(y)
        y16 = ttnn.typecast(yt, ttnn.bfloat16)
        ttnn.deallocate(yt)
        return ttnn.reshape(ttnn.to_layout(y16, ttnn.ROW_MAJOR_LAYOUT), (1, d_o, h_o, w_o, c_o))


def build(device, plan, spec, hw):
    import ttnn  # noqa: F401
    from tt_flexray.tt import ops
    from tt_flexray.tt.network import TTFlexrayUNet
    from tt_flexray.tt.profiles import PROFILES
    base, mods = parse_variant(spec)
    net = TTFlexrayUNet(device, plan, PROFILES[base], hw)
    named = {f"enc{i}": b for i, b in enumerate(net.down)} | {f"dec{i}": b for i, b in enumerate(net.up)}
    for knob, value, blocks in mods:
        for name in blocks:
            if name == "head" and knob != "conv" and len(blocks) > 1:
                continue
            if knob == "w":
                assert value in ("float32", "split"), value
                if name == "head":
                    net.head = Fp32Conv(net.head, plan.head[1], value == "split")
                    continue
                b, blk = named[name], (plan.down + plan.up)[BLOCKS.index(name)]
                b.convs = [Fp32Conv(cv, bias, value == "split") for cv, (_, bias) in zip(b.convs, blk.convs)]
                if b.shortcut:
                    b.shortcut = (Fp32Conv(b.shortcut[0], blk.shortcut[0][1], value == "split"), b.shortcut[1])
            elif knob == "conv":
                cfg = ops.kernel_config(device, value, True)
                if name == "head":
                    net.head.kcfg = cfg
                    continue
                b = named[name]
                for c in b.convs + ([b.shortcut[0]] if b.shortcut else []):
                    c.kcfg = cfg
            elif knob == "ups":
                if not name.startswith("dec"):
                    continue
                i = int(name[3:])
                net.ups[i] = ops.Upsample2x(device, net.ups[i].h, net.ups[i].w, PROFILES["accurate"])
            elif knob == "norm" and name != "head":
                b, blk = named[name], (plan.down + plan.up)[BLOCKS.index(name)]
                prof = replace(PROFILES[base], norm_dtype=value)
                b.norms = [ops.Norm(device, g, be, plan.eps, True, prof) for g, be in blk.norms]
                if b.shortcut:
                    (_, _), (g, be) = blk.shortcut
                    b.shortcut = (b.shortcut[0], ops.Norm(device, g, be, plan.eps, False, prof))
            else:
                raise ValueError(f"unknown knob {knob} on {name}")
    return net


def trace_ms(device, spec, members, x, traced_ensemble, warmup=3, n=20):
    """p50 / p90 ms of `n` replays (execute_trace + synchronize_device, as tt_flexray.speed) of the 5 members captured as one trace, after `warmup` replays."""
    import ttnn
    from tt_flexray.tt.layout import prepare_plan
    from tt_flexray.tt.profiles import PROFILES
    base, _ = parse_variant(spec)
    nets = [build(device, prepare_plan(m, PROFILES[base].split_input), spec, (256, 256)) for m in members.values()]
    for net in nets:
        net.forward(x)
    ens = traced_ensemble(nets)
    ens.capture(x)
    try:
        for _ in range(warmup):
            ens.replay(blocking=True)
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            ens.replay(blocking=False)
            ttnn.synchronize_device(device)
            ts.append((time.perf_counter() - t) * 1e3)
    finally:
        ens.close()
    return {"p50": round(float(np.percentile(ts, 50)), 2), "p90": round(float(np.percentile(ts, 90)), 2), "n": n}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--time", action="store_true", help="also time 20 warm forwards of one member (no stage readback)")
    ap.add_argument("--trace-time", action="store_true",
                    help="also time 20 replays of the 5 members as one trace (the speed table's device_trace row)")
    a = ap.parse_args(argv)
    import ttnn
    from tt_flexray import config
    from tt_flexray.reference.members import load_member, load_segmenter
    from tt_flexray._vendor.tt_med_common.unet.compare import metrics
    from tt_flexray.tt.layout import prepare_plan
    from tt_flexray.tests.test_e2e_device import gate_failures
    from tt_flexray.tests.test_gates import GATES_FILE, failed_stages
    sys_path_scripts = REPO / "code" / "scripts"
    import sys
    sys.path.insert(0, str(sys_path_scripts))
    from e2e_dice import ensemble_probs, summarize

    gates = json.loads(GATES_FILE.read_text())
    labels = load_segmenter(config.MEMBERS).label_names
    toes = labels.index("toes")
    xs = {s: torch.from_numpy(np.load(TENSORS / s / "input.npy")) for s in SAMPLES}
    refs = {s: ensemble_probs([np.load(TENSORS / s / m / "logits.npy") for m in config.MEMBERS]) for s in SAMPLES}
    members = {m: load_member(m) for m in config.MEMBERS}
    results = json.loads(a.out.read_text()) if a.out.is_file() else {}
    from tt_flexray.tt.trace import DEFAULT_TRACE_REGION_SIZE, TracedEnsemble
    device = ttnn.open_device(device_id=0, l1_small_size=32768,
                              trace_region_size=DEFAULT_TRACE_REGION_SIZE if a.trace_time else 0)
    try:
        for spec in a.variants:
            try:
                base, _ = parse_variant(spec)
                from tt_flexray.tt.profiles import PROFILES
                row = {"stage_fails": {}, "stage": {}, "e2e": {}}
                logits = {s: [] for s in SAMPLES}
                t0 = time.time()
                for m in config.MEMBERS:
                    plan = prepare_plan(members[m], PROFILES[base].split_input)
                    net = build(device, plan, spec, (256, 256))
                    for s in SAMPLES:
                        got = net.stages(xs[s])
                        st = {}
                        for k, v in got.items():
                            ref = torch.from_numpy(np.load(TENSORS / s / m / f"{k}.npy"))
                            st[k] = {**metrics(v, ref), "finite": bool(torch.isfinite(v).all())}
                        run = {"profile": base, "stages": st}
                        row["stage_fails"][f"{s}__{m}"] = failed_stages(run, gates)
                        row["stage"][f"{s}__{m}"] = {k: [round(v["pcc"], 6), round(v["nrmse"], 5)]
                                                     for k, v in st.items()}
                        logits[s].append(got["logits"].numpy())
                    if a.time and m == config.FLAGSHIP:
                        inp = net.upload(xs["chest_pa_cc0"])
                        for _ in range(3):
                            ttnn.deallocate(net.forward_device(inp))
                        ttnn.synchronize_device(device)
                        t = time.perf_counter()
                        for _ in range(20):
                            ttnn.deallocate(net.forward_device(inp))
                        ttnn.synchronize_device(device)
                        row["flagship_forward_ms_eager"] = round((time.perf_counter() - t) / 20 * 1e3, 2)
                        ttnn.deallocate(inp)
                    del net
                for s in SAMPLES:
                    probs = ensemble_probs(logits[s])
                    res = summarize(probs, refs[s], labels) | {"profile": base}
                    p, r = probs[0, toes], refs[s][0, toes]
                    at = int(torch.argmax(r))
                    row["e2e"][s] = {"mean_dice_fg": res["mean_dice_fg"], "pixel_agreement": res["pixel_agreement"],
                                     "prob_nrmse": res["prob_nrmse"],
                                     "fails": [f.split()[0] for f in gate_failures(res)],
                                     "toes_max_tt": float(p.max()), "toes_max_fp32": float(r.max()),
                                     "toes_at_fp32_argmax": [float(p.flatten()[at]), float(r.flatten()[at])],
                                     "min_dice_label": res["min_dice_label"], "min_dice_fg": res["min_dice_fg"]}
                if a.trace_time:
                    row["trace_ms"] = trace_ms(device, spec, members, xs["chest_pa_cc0"], TracedEnsemble)
                row["wall_s"] = round(time.time() - t0, 1)
                results[spec] = row
                fails = {k: v for k, v in row["stage_fails"].items() if v}
                print(spec, json.dumps({"stage_fails": fails, "e2e": row["e2e"],
                                        "ms": row.get("flagship_forward_ms_eager"), "trace_ms": row.get("trace_ms")}),
                      flush=True)
                a.out.parent.mkdir(parents=True, exist_ok=True)
                a.out.write_text(json.dumps(results, indent=1) + "\n")
            except Exception as e:  # a variant the op refuses (L1, dtype) must not stop the sweep
                print(spec, "FAILED", repr(e)[:500], flush=True)
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
