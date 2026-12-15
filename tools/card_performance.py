"""Rewrite the card's `performance:` block in tt-model.yaml from the committed device results and the frozen gates:
the ttsim tables from eval/stage_pcc and eval/e2e, then, when a p150 run is on record, its own section from
packaging/evidence/p150/wavefive-r7-9700x (stage PCC, live end-to-end Dice, Dice per structure family, the speed
table, the precision sweeps).

python tools/card_performance.py (repo root, not shipped in the image)
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
P150_REL = "packaging/evidence/p150/wavefive-r7-9700x"
P150 = REPO / P150_REL
SWEEP = P150 / "precision"
PLATFORM_LINE = {"wavefive-r7-9700x": "WAVEFIVE test PC: AMD Ryzen 7 9700X, ASRock B850M, 64 GB DDR5, Tenstorrent p150a "
                                      "(PCIe Gen5 x16), Ubuntu 24.04.5, tt-metal 18b718f8"}
sys.path.insert(0, str(REPO / "code"))
MEMBERS = ["flux0375", "flux000", "flux025", "flux050", "flux075"]
GROUPS = {"encoder stages enc0 to enc6": [f"enc{i}" for i in range(7)],
          "decoder stages dec0 to dec5": [f"dec{i}" for i in range(6)], "logits": ["logits"]}
SAMPLES = {"chest_pa_cc0": ("chest radiograph", "gate"), "hand_pa_cc0": ("hand radiograph", "held-out")}
FAMILIES = {
    "skull, shoulder and sternum": ("skull", "scapulae", "clavicles", "humeri", "sternum"),
    "hand and forearm bones": ("phalanges", "metacarpals", "carpals", "radii", "ulnae"),
    "leg, foot and pelvis bones": ("tibiae", "femurs", "patellae", "fibulae", "metatarsals", "tarsals", "toes", "hips",
                                   "sacrum"),
    "ribs": tuple(f"rib_{i}" for i in range(1, 13)),
    "vertebrae": tuple(f"vertebra_{p}{i}" for p, n in (("c", 7), ("t", 12), ("l", 5)) for i in range(1, n + 1)),
    "lungs and heart": ("lungs", "heart"),
    "kidneys, liver and spleen": ("kidneys", "liver", "spleen"),
}


def family_of(label):
    return next((f for f, labs in FAMILIES.items() if label in labs), None)


def family_dice(per_label):
    """{family: {mean, min, n}} over the foreground structures present in per_label (an e2e record's Dice)."""
    out = {}
    for fam, labs in FAMILIES.items():
        v = [per_label[lab] for lab in labs if lab in per_label]
        if v:
            out[fam] = {"mean": round(sum(v) / len(v), 6), "min": round(min(v), 6), "n": len(v)}
    return out
NO_SPEED = ("Speed on p150 hardware: not measured. This package has not been run on a p150; every device number "
            "above was measured on the ttsim simulator (tt-metal v0.81.0-rc1, `18b718f8`), and simulator run times "
            "are not hardware latency.")


def runs():
    return [json.loads(p.read_text()) for p in sorted((REPO / "eval/stage_pcc").glob("*.json"))]


def e2e(sample, profile):
    p = REPO / "eval/e2e" / f"{sample}__{profile}__5members__cached.json"
    return json.loads(p.read_text()) if p.exists() else None


def cell(r, key, fmt):
    return "–" if r is None else format(r[key], fmt)


def block():
    gates = json.loads((REPO / "code/tt_flexray/tests/test_pcc_device.gates.json").read_text())["profiles"]
    rs = runs()
    out = ["Both profiles keep bf16 activations and bf16 conv weights with fp32 accumulation; `fast` runs HiFi2 convs "
           "except in the first encoder block (enc0, HiFi4) and bf16 upsample matrices, `accurate` (the default) HiFi4 "
           "convs and fp32 upsample matrices. The fp32 CPU "
           "reference is the upstream torch ensemble on CPU: same weights, same preprocessing, same input. Device "
           "masks are the mean of the 5 member probabilities at threshold 0.5, compared per structure with the fp32 "
           "CPU masks; the mean Dice is over the structures present in either mask. The two inputs are the CC0 "
           "sample radiographs shipped with the package; no labelled dataset was run on the device.", "",
           "| eval | split | this package, fast (ttsim) | this package, accurate (ttsim) | fp32 CPU reference | N |",
           "| --- | --- | --- | --- | --- | --- |"]
    for sample, (name, split) in SAMPLES.items():
        f, a = e2e(sample, "fast"), e2e(sample, "accurate")
        n = "/".join(str((r or {}).get("n_labels_fg", "–")) for r in (f, a))
        out += [f"| Mean per-structure Dice vs fp32 CPU masks, {name} ({n} structures, fast/accurate) | {split} | "
                f"{cell(f, 'mean_dice_fg', '.4f')} | {cell(a, 'mean_dice_fg', '.4f')} | 1 | 1 |",
                f"| Pixel agreement with fp32 CPU masks, {name} | {split} | {cell(f, 'pixel_agreement', '.5f')} | "
                f"{cell(a, 'pixel_agreement', '.5f')} | 1 | 1 |",
                f"| Ensemble probability PCC vs fp32 CPU, {name} | {split} | {cell(f, 'prob_pcc', '.6f')} | "
                f"{cell(a, 'prob_pcc', '.6f')} | 1 | 1 |"]
    out += ["| Lung Dice vs Montgomery County CXR ground truth (fp32 CPU only; the device never ran it) | held-out | "
            "– | – | 0.832 | 20 |", "",
            "The lowest per-structure Dice values come from structures of a few pixels on the 256 x 256 canvas: " +
            "; ".join(f"{name}, `{p}`: {r['min_dice_label']} {r['min_dice_fg']:.3f}"
                      for sample, (name, _) in SAMPLES.items() for p in ("fast", "accurate")
                      if (r := e2e(sample, p))) + ".",
            "", fast_choice_line(), "",
            "| stage | PCC gate | fast (ttsim) | accurate (ttsim) | N |", "| --- | --- | --- | --- | --- |"]
    for split_name, sample in (("gate", "chest_pa_cc0"), ("held-out", "hand_pa_cc0")):
        for gname, ks in GROUPS.items():
            vals, ns = {}, {}
            for prof in ("fast", "accurate"):
                sel = [r for r in rs if r["sample"] == sample and r["profile"] == prof and not r["control"]]
                vals[prof] = f"{min(r['stages'][k]['pcc'] for r in sel for k in ks):.6f}" if sel else "–"
                ns[prof] = len(sel)
            gate = "/".join(f"{min(gates[p]['stages'][k]['pcc_min'] for k in ks):.4f}" for p in ("fast", "accurate")
                            if p in gates)
            n = "/".join(str(ns[p]) for p in ("fast", "accurate"))
            out.append(f"| {split_name} sample, {gname}, minimum over members | {gate} | {vals['fast']} | "
                       f"{vals['accurate']} | {n} |")
    out += ["", "PCC is per stage against the fp32 CPU tensors of the same member and input; the gate column is "
            "fast/accurate, N is the member count per profile, and each stage also has an NRMSE gate. Gates were "
            "frozen at the first green run on the gate sample and are never loosened; held-out runs are checked against "
            "the same gates. The `accurate` PCC gates are 0.9994 at every stage while the gate-sample values are 0.99994 "
            "or higher, so in that profile the NRMSE gates are the binding ones."]
    for prof in ("fast", "accurate"):
        held = [r for r in rs if r["sample"] == "hand_pa_cc0" and r["profile"] == prof and not r["control"]]
        if not held or prof not in gates:
            continue
        g = gates[prof]["stages"]
        bad = {r["member"]: [k for k in g if not (r["stages"][k]["finite"] and r["stages"][k]["pcc"] >= g[k]["pcc_min"]
                                                  and r["stages"][k]["nrmse"] <= g[k]["nrmse_max"])] for r in held}
        fails = {m: ks for m, ks in bad.items() if ks}
        out.append(f"Held-out sample, `{prof}`: {len(held) - len(fails)} of {len(held)} members pass every stage gate" +
                   ("" if not fails else "; " + "; ".join(f"{m} fails {', '.join(ks)} (NRMSE or PCC over the gate)"
                                                          for m, ks in fails.items())) + ".")
    ctl = [r for r in rs if r["control"]]
    if ctl:
        parts = []
        for r in ctl:
            g = gates[r["profile"]]["stages"]
            failed = [k for k in g if not (r["stages"][k]["finite"] and r["stages"][k]["pcc"] >= g[k]["pcc_min"]
                                           and r["stages"][k]["nrmse"] <= g[k]["nrmse_max"])]
            first = failed[0] if failed else None
            parts.append(f"`{r['control']}` ({r['profile']}) fails {len(failed)} of {len(g)} stage gates, first at "
                         f"{first} with PCC {r['stages'][first]['pcc']:.4f}" if first else
                         f"`{r['control']}` ({r['profile']}) passes every gate")
        out += ["", "Negative controls (deliberately broken flagship networks): `swap_skip` concatenates the decoder "
                "inputs in the wrong order, `flip_kernels` rotates every 3x3 kernel by 180 degrees. " +
                "; ".join(parts) + "."]
    out += ["", *(p150_block(gates) if p150_on_record() else [NO_SPEED])]
    return "\n".join(out)


def fast_choice_line():
    """Why `fast` runs enc0 at HiFi4: sweep 3 of the p150 run, HiFi2 everywhere against HiFi4 in enc0 only."""
    s3 = json.loads((SWEEP / "sweep3.json").read_text())
    old, new = s3["fast+conv=HiFi2@enc0"], s3["fast+conv=HiFi4@enc0"]
    assert any(old["stage_fails"].values()) and not any(new["stage_fails"].values())
    assert not any(v["fails"] for v in new["e2e"].values())
    hand = old["e2e"]["hand_pa_cc0"]
    gate = json.loads((REPO / "code/tt_flexray/tests/test_e2e_device.gates.json").read_text())["gates"]
    fails = "; ".join(f"{k.split('__')[1]} {', '.join(v)}" for k, v in old["stage_fails"].items() if v)
    return ("The hand sample was not used to freeze any gate. It was used once to choose the `fast` precision: with "
            f"HiFi2 in every conv, `fast` fails the held-out stage gates ({fails}) and switches on one toes pixel "
            f"({hand['toes_max_tt']:.3f} on the device, fp32 toes maximum {hand['toes_max_fp32']:.3f}), so the hand "
            f"mean Dice is {hand['mean_dice_fg']:.3f} against the frozen gate-split threshold of "
            f"{gate['fast:gate.mean_dice_fg']['threshold']}. A per-block precision sweep on the p150 "
            f"(`tools/precision_sweep.py`, `{P150_REL}/precision/sweep3.json`) traces that error to the first encoder "
            "block (enc0), the one that reads the image; HiFi4 there alone clears every gate, at "
            f"{new['trace_ms']['p50']:.2f} against {old['trace_ms']['p50']:.2f} ms p50 of the 5-member trace in the same "
            "sweep. Since then, the hand results of `fast` are no longer an untouched held-out check.")


def p150_on_record():
    return any((P150 / "stage_pcc").glob("*.json"))


def failed_stages(run, gates):
    g = gates[run["profile"]]["stages"]
    return [k for k in g if not (run["stages"][k]["finite"] and run["stages"][k]["pcc"] >= g[k]["pcc_min"]
                                 and run["stages"][k]["nrmse"] <= g[k]["nrmse_max"])]


def p150_e2e(sample, profile, mode="live", control=None, n=5):
    tag = "__".join([sample, profile, f"{n}members", mode] + ([control] if control else []))
    p = P150 / "e2e" / f"{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def stage_miss(run, k, gates):
    s, g = run["stages"][k], gates[run["profile"]]["stages"][k]
    return f"{k} (NRMSE {s['nrmse']:.5f} against {g['nrmse_max']}, PCC {s['pcc']:.6f} against {g['pcc_min']})"


def accurate_fix_line():
    """The cheapest variant of the accurate dec0 sweep (precision/sweep4.json of the WAVEFIVE evidence) that passes every stage gate."""
    s4 = json.loads((SWEEP / "sweep4.json").read_text())
    base = json.loads((SWEEP / "sweep3.json").read_text())["accurate"]["trace_ms"]["p50"]
    ok = {k: v["trace_ms"]["p50"] for k, v in s4.items() if not any(v["stage_fails"].values())}
    assert all(any(v["stage_fails"].values()) for k, v in s4.items() if k.endswith("@enc5,enc6,dec0"))
    best = min(ok, key=ok.get)
    assert best == "accurate+w=split@enc0,enc1,enc2,enc3,enc4,enc5,enc6,dec0", best
    return (f"In a per-block precision sweep on the p150 (`{P150_REL}/precision/sweep4.json`), the cheapest variant that "
            "clears this miss runs the convs of enc0 to enc6 and dec0 on fp32 operands split into bf16 pairs, at a "
            f"5-member trace p50 of {ok[best]:.1f} ms against {base:.1f} ms. The variants with fp32 operands in enc5, enc6 "
            "and dec0 only still miss, so `accurate` keeps its graph and this miss.")


def p150_block(gates):
    from tt_flexray import speed
    env = json.loads((P150 / "env.json").read_text())
    plat = json.loads((P150 / "platform.json").read_text())
    rs = [json.loads(p.read_text()) for p in sorted((P150 / "stage_pcc").glob("*.json"))]
    vs = json.loads((P150 / "logits_vs_ttsim.json").read_text()) if (P150 / "logits_vs_ttsim.json").is_file() else None
    smoke = {p: json.loads((P150 / f"server_smoke.{p}.json").read_text()) for p in speed.PROFILES
             if (P150 / f"server_smoke.{p}.json").is_file()}
    out = [f"Platform: {PLATFORM_LINE[plat['label']]}.", "",
           f"Results on a p150a ({env['recorded_at'][:10]}; tt-metal v0.81.0-rc1, `{env['tt_metal_rev'][:8]}`; "
           "worker dispatch, 11 x 10 grid; fast dispatch, 1 command queue). Every member ran on the card in both "
           "profiles; the fp32 CPU reference is the same as above. The tables above stay the ttsim ones." +
           (f" The per-stage runs left device logits bit-identical to the ttsim device logits in {vs['bitwise_equal']} "
            f"of {vs['compared']} runs (`logits_vs_ttsim.json`), so the stage gate results, the held-out failures "
            "and the negative controls repeat the ttsim ones exactly." if vs else "") +
           " The end-to-end rows below are the live path: the upstream segmenter from the image file with the 5 TT "
           "members (preprocessing, ensemble mean and threshold are upstream code)." + (
               f" Its input differs from the cached ttsim input by at most "
               f"{max(vs['live_input_max_abs_diff_vs_golden'].values()):.1e} (float32 rounding of the host "
               "preprocessing), which moves a few mask pixels." if vs else "") + " " + ("The served smoke test passed in " + " and ".join(
               f"`{p}` (pixel-count disagreement {t['metrics']['count_disagreement']:.5f}, gate 0.02)"
               for p, t in smoke.items() if t["pass"]) + ". " if smoke else "") +
           f"Evidence: `{P150_REL}/`.", "",
           "| eval (p150, live, 5 members) | split | fast (p150) | accurate (p150) | fast (ttsim) | accurate (ttsim) |",
           "| --- | --- | --- | --- | --- | --- |"]
    for sample, (name, split) in SAMPLES.items():
        pf, pa, sf, sa = p150_e2e(sample, "fast"), p150_e2e(sample, "accurate"), e2e(sample, "fast"), e2e(sample, "accurate")
        for key, label, fmt in (("mean_dice_fg", "Mean per-structure Dice vs fp32 CPU masks", ".4f"),
                                ("pixel_agreement", "Pixel agreement with fp32 CPU masks", ".5f"),
                                ("prob_pcc", "Ensemble probability PCC vs fp32 CPU", ".6f"),
                                ("prob_nrmse", "Ensemble probability NRMSE vs fp32 CPU", ".5f")):
            out.append(f"| {label}, {name} | {split} | {cell(pf, key, fmt)} | {cell(pa, key, fmt)} | "
                       f"{cell(sf, key, fmt)} | {cell(sa, key, fmt)} |")
    out += ["", "Mean Dice per structure family (structures present in either mask; minimum in brackets):", "",
            "| sample | family | N | fast (p150) | fast (ttsim) | accurate (p150) | accurate (ttsim) |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for sample, (name, _) in SAMPLES.items():
        recs = {k: r for k, r in (("pf", p150_e2e(sample, "fast")), ("sf", e2e(sample, "fast")),
                                  ("pa", p150_e2e(sample, "accurate")), ("sa", e2e(sample, "accurate"))) if r}
        fams = {k: family_dice(r["per_label_dice"]) for k, r in recs.items()}
        for fam in FAMILIES:
            if not any(fam in f for f in fams.values()):
                continue
            n = max(f.get(fam, {}).get("n", 0) for f in fams.values())
            c = [f"{fams[k][fam]['mean']:.4f} ({fams[k][fam]['min']:.3f})" if k in fams and fam in fams[k] else "–"
                 for k in ("pf", "sf", "pa", "sa")]
            out.append(f"| {name} | {fam} | {n} | " + " | ".join(c) + " |")
    out += ["", "| stage (p150) | PCC gate | fast PCC min | fast NRMSE max | accurate PCC min | accurate NRMSE max | N |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for split_name, sample in (("gate", "chest_pa_cc0"), ("held-out", "hand_pa_cc0")):
        for gname, ks in GROUPS.items():
            c, ns = [], []
            for prof in ("fast", "accurate"):
                sel = [r for r in rs if r["sample"] == sample and r["profile"] == prof and not r["control"]]
                c += [f"{min(r['stages'][k]['pcc'] for r in sel for k in ks):.6f}" if sel else "–",
                      f"{max(r['stages'][k]['nrmse'] for r in sel for k in ks):.5f}" if sel else "–"]
                ns.append(str(len(sel)))
            gate = "/".join(f"{min(gates[p]['stages'][k]['pcc_min'] for k in ks):.4f}" for p in ("fast", "accurate"))
            miss = [f"{prof} {r['member']} {k}" for prof in ("fast", "accurate")
                    for r in rs if r["sample"] == sample and r["profile"] == prof and not r["control"]
                    for k in failed_stages(r, gates) if k in ks]
            label = f"{split_name} sample, {gname}, over members" + (f" ({', '.join(miss)} misses its stage gate, below)"
                                                                      if miss else "")
            out.append(f"| {label} | {gate} | " + " | ".join(c) + f" | {'/'.join(ns)} |")
    out.append("")
    for split_name, sample in (("Gate", "chest_pa_cc0"), ("Held-out", "hand_pa_cc0")):
        for prof in ("fast", "accurate"):
            sel = [r for r in rs if r["sample"] == sample and r["profile"] == prof and not r["control"]]
            if not sel:
                continue
            fails = {r["member"]: (r, failed_stages(r, gates)) for r in sel}
            fails = {m: rk for m, rk in fails.items() if rk[1]}
            out.append(f"{split_name} sample on the p150, `{prof}`: {len(sel) - len(fails)} of {len(sel)} members pass "
                       "every stage gate" + ("" if not fails else "; " + "; ".join(
                           f"{m} fails " + ", ".join(stage_miss(r, k, gates) for k in ks)
                           for m, (r, ks) in fails.items())) + ".")
            if split_name == "Held-out" and prof == "accurate" and fails:
                out.append(accurate_fix_line())
    ctl = [r for r in rs if r["control"]]
    if ctl:
        parts = []
        for r in ctl:
            f = failed_stages(r, gates)
            parts.append(f"`{r['control']}` ({r['profile']}) fails {len(f)} of {len(gates[r['profile']]['stages'])}"
                         + (f", first at {f[0]} with PCC {r['stages'][f[0]]['pcc']:.4f}" if f else ""))
        out.append("Negative controls on the p150: " + "; ".join(parts) + ".")
    trace = {p: json.loads((P150 / f"trace_equal.{p}.json").read_text()) for p in speed.PROFILES
             if (P150 / f"trace_equal.{p}.json").is_file()}
    tables = {p: json.loads((P150 / f"speed_table.{p}.json").read_text()) if (P150 / f"speed_table.{p}.json").is_file()
              else None for p in speed.PROFILES}
    out += ["", "### Speed on a p150", "",
            "Warm, batch 1, the chest sample (`chest_pa_cc0.jpg`), all 5 members, 1 command queue, fast dispatch, "
            "worker dispatch (11 x 10 grid); p50 and p90 over N calls after the warm-up calls. The trace row replays "
            "the 5 member UNets captured as one metal trace (`code/tt_flexray/tt/trace.py`). The Python API and the "
            "server capture that trace at load when fast dispatch is available and replay it on every call; "
            "`/info.execution` and each response's `execution` name the path that ran, and a failed capture or "
            "replay falls back to the untraced members. `code/scripts/bench.py --speed-table` measures one profile "
            "and `packaging/speed_table.py` writes the rows here."]
    untraced = {p: t["trace"]["untraced_model_call"] for p, t in tables.items()
                if t and "untraced_model_call" in t.get("trace", {})}
    if untraced:
        out.append("In the same run the untraced API call took " + "; ".join(
            f"{u['p50_ms']:.1f} ms p50 (`{p}`, N={u['n']})" for p, u in untraced.items()) + ".")
        if {"fast", "accurate"} <= set(untraced) and untraced["fast"]["p50_ms"] > untraced["accurate"]["p50_ms"]:
            out.append("The untraced `fast` call is slower than `accurate` here although its device time is shorter; "
                       "their minimums are close ("
                       f"{untraced['fast']['min_ms']:.1f} and {untraced['accurate']['min_ms']:.1f} ms) and the host load "
                       "average was higher at the start of the `fast` run (below), so the gap is most likely host "
                       "load (not isolated).")
    threads = json.loads((P150 / "platform.json").read_text())["threads"]
    load = {p: t["config"]["host_loadavg_1_5_15"] for p, t in tables.items()
            if t and "host_loadavg_1_5_15" in t["config"]}
    if load:
        out.append("Host 1-minute load average at the start of each profile's run: " + "; ".join(
            f"{v['before'][0]:.2f} (`{p}`)" for p, v in load.items()) + f" on {threads} CPU threads; the card lock was held for "
            "the whole speed run.")
    if trace:
        out.append("Traced logits equal the untraced logits bit for bit: " + "; ".join(
            f"`{p}` {sum(all(v) for v in t['bitwise_equal'].values())} of {len(t['bitwise_equal'])} images, "
            f"{len(t['members'])} members" for p, t in trace.items()) + ".")
    api = {p: json.loads((P150 / f"api_trace_equal.{p}.json").read_text()) for p in speed.PROFILES
           if (P150 / f"api_trace_equal.{p}.json").is_file()}
    if api:
        out.append("Through the Python API, the traced call's masks and probabilities equal the untraced call's bit "
                   "for bit: " + "; ".join(
                       f"`{p}` {sum(all(v.values()) for v in t['bitwise_equal'].values())} of "
                       f"{len(t['bitwise_equal'])} images" for p, t in api.items()) + ".")
    out += ["", "<!-- speed-table:begin -->", *speed.render(tables), "<!-- speed-table:end -->"]
    return out


def main():
    y = REPO / "tt-model.yaml"
    s = y.read_text()
    body = "\n".join(("    " + line) if line else "" for line in block().split("\n"))
    s2, n = re.subn(r"(  performance: \|\n)(.*?)(\n  limitations:)", lambda m: m.group(1) + body + m.group(3), s,
                    flags=re.S)
    assert n == 1, "performance block not found"
    y.write_text(s2)
    print(block())


if __name__ == "__main__":
    main()
