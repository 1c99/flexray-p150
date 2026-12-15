"""Write SIM_RESULTS.md from the committed result JSON (eval/stage_pcc, eval/e2e, the frozen gates).

python tools/sim_results.py (repo root, not shipped in the image)
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STAGES = ["enc0", "enc1", "enc2", "enc3", "enc4", "enc5", "enc6", "dec0", "dec1", "dec2", "dec3", "dec4", "dec5", "logits"]


def _load(d):
    return [(p, json.loads(p.read_text())) for p in sorted((REPO / d).glob("*.json"))]


def main():
    gates_p = REPO / "code/tt_flexray/tests/test_pcc_device.gates.json"
    gates = json.loads(gates_p.read_text())["profiles"] if gates_p.exists() else {}
    out = ["# SIM_RESULTS", "",
           "Every number is measured on ttsim (tt-metal v0.81.0-rc1 `18b718f8`, slow dispatch) by the command named, "
           "and copied by `tools/sim_results.py` from the JSON in the last column. Sim wall times are "
           "simulator times in a shared VM, not hardware speed.", "",
           "## Per-stage PCC / NRMSE of one member vs its fp32 goldens (`scripts/stage_pcc.py`)", ""]
    for profile in ("accurate", "fast"):
        g = gates.get(profile, {}).get("stages", {})
        rows = [(p, r) for p, r in _load("eval/stage_pcc") if r["profile"] == profile]
        if not rows:
            continue
        out += [f"### {profile}", "", "| run | " + " | ".join(STAGES) + " | min PCC | max NRMSE | gates | sim wall s | file |",
                "|---" * (len(STAGES) + 6) + "|"]
        if g:
            out.append("| **gate** (PCC >= / NRMSE <=) | " + " | ".join(
                f"{g[s]['pcc_min']:.4f} / {g[s]['nrmse_max']:.3f}" for s in STAGES) + " | | | | | `" +
                gates_p.relative_to(REPO).as_posix() + "` |")
        for p, r in rows:
            st = r["stages"]
            bad = [k for k in g if not (st[k]["finite"] and st[k]["pcc"] >= g[k]["pcc_min"] and st[k]["nrmse"] <= g[k]["nrmse_max"])]
            verdict = "–" if not g else ("pass" if not bad else "FAIL " + ", ".join(bad))
            name = f"{r['sample']} {r['member']}" + (f" **control {r['control']}**" if r["control"] else "")
            out.append(f"| {name} | " + " | ".join(f"{st[s]['pcc']:.5f} / {st[s]['nrmse']:.4f}" for s in STAGES) +
                       f" | {min(st[s]['pcc'] for s in STAGES):.5f} | {max(st[s]['nrmse'] for s in STAGES):.4f} | {verdict} | "
                       f"{r['sim_wall_s']['forward']:.0f} | `{p.relative_to(REPO).as_posix()}` |")
        out.append("")
    e2e = _load("eval/e2e")
    if e2e:
        out += ["## End to end: TT masks vs fp32 masks of the same members (`scripts/e2e_dice.py`)", "",
                "| sample | profile | members | mode | control | pixel agreement | mean Dice (fg) | min Dice (fg) | worst label | max abs prob diff | ensemble prob PCC / NRMSE | file |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for p, r in e2e:
            out.append(f"| {r['sample']} | {r['profile']} | {len(r['members'])} | {r['mode']} | {r.get('control') or ''} | "
                       f"{r['pixel_agreement']:.5f} | {r['mean_dice_fg']:.4f} | {r['min_dice_fg']:.4f} | "
                       f"{r['min_dice_label']} | {r['max_abs_prob_diff']:.4f} | {r.get('prob_pcc', float('nan')):.5f} / {r.get('prob_nrmse', float('nan')):.4f} | `{p.relative_to(REPO).as_posix()}` |")
        out.append("")
    (REPO / "SIM_RESULTS.md").write_text("\n".join(out) + "\n")
    print("wrote SIM_RESULTS.md")


if __name__ == "__main__":
    main()
