"""Freeze per-stage PCC and NRMSE gates per profile from the committed gate-split device runs (eval/stage_pcc/*.json
of chest_pa_cc0 without a control; held-out runs never feed a gate), into code/tt_flexray/tests/test_pcc_device.gates.json. A profile that already has gates keeps
them (frozen at first green, never loosened); --check only reports.

PCC gate = min PCC over runs, rounded down to 4 decimals, minus 0.0005. NRMSE gate = 1.5 x max NRMSE, rounded up
to 3 decimals. A run with a non-finite stage is never used to freeze.

python scripts/freeze_gates.py [--check] [--profile fast|accurate]
"""
import argparse
import datetime
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "eval" / "stage_pcc"
GATES = REPO / "code" / "tt_flexray" / "tests" / "test_pcc_device.gates.json"
E2E_GATES = REPO / "code" / "tt_flexray" / "tests" / "test_e2e_device.gates.json"
SPLIT_OF_SAMPLE = {"chest_pa_cc0": "gate", "hand_pa_cc0": "heldout"}


def load_runs():
    return [json.loads(p.read_text()) | {"source": str(p.relative_to(REPO))} for p in sorted(RUNS.glob("*.json"))]


def propose(runs, profile):
    clean = [r for r in runs if r["profile"] == profile and not r["control"] and SPLIT_OF_SAMPLE[r["sample"]] == "gate"
             and r["stages"] and all(s["finite"] for s in r["stages"].values())]
    if not clean:
        return None
    stages = {}
    for k in clean[0]["stages"]:
        pcc = min(r["stages"][k]["pcc"] for r in clean)
        nrmse = max(r["stages"][k]["nrmse"] for r in clean)
        stages[k] = {"pcc_min": round(math.floor(pcc * 1e4) / 1e4 - 0.0005, 4),
                     "nrmse_max": math.ceil(nrmse * 1.5 * 1e3) / 1e3,
                     "value_at_freeze": {"pcc": pcc, "nrmse": nrmse}}
    return {"frozen_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "sources": [r["source"] for r in clean], "stages": stages}


def propose_e2e(results, existing, profiles):
    """New e2e gates from the gate-split 5-member cached runs: mean foreground Dice and pixel agreement, each frozen
    at its value rounded down to 3 decimals minus 0.005 (Dice) or 0.0005 (agreement). Held-out runs are checked
    against the gate-split keys and never feed a gate; existing keys are never touched; a run with a non-finite metric is refused."""
    new = {}
    for r in results:
        if (r.get("control") or len(r["members"]) != 5 or r["mode"] != "cached" or r["profile"] not in profiles
                or SPLIT_OF_SAMPLE[r["sample"]] != "gate"
                or not all(math.isfinite(r[m]) for m in ("mean_dice_fg", "pixel_agreement"))):
            continue
        for metric, margin in (("mean_dice_fg", 0.005), ("pixel_agreement", 0.0005)):
            key = f"gate.{metric}" if r["profile"] == "accurate" else f"{r['profile']}:gate.{metric}"
            v = r[metric]
            if key in existing or key in new:
                continue
            new[key] = {"profile": r["profile"], "threshold": round(math.floor(v * 1e3) / 1e3 - margin, 4),
                        "direction": "min", "metric": metric, "value_at_freeze": v,
                        "frozen_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                        "sources": [r["source"]]}
    return new


def freeze_e2e(check: bool, profiles):
    g = json.loads(E2E_GATES.read_text())
    results = [json.loads(p.read_text()) | {"source": str(p.relative_to(REPO))}
               for p in sorted((REPO / "eval" / "e2e").glob("*.json"))]
    new = propose_e2e(results, g["gates"], profiles)
    for k, v in new.items():
        print("e2e", k, v["threshold"], v["value_at_freeze"])
    if not check:
        g["gates"].update(new)
        E2E_GATES.write_text(json.dumps(g, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--profile", choices=("fast", "accurate"), help="freeze only this profile (default: both)")
    a = ap.parse_args()
    gates = json.loads(GATES.read_text()) if GATES.exists() else {
        "version": 1, "note": "Per-stage gates of one member vs its fp32 goldens; frozen at the first green "
                              "run of each profile by scripts/freeze_gates.py; never loosen.", "profiles": {}}
    runs = load_runs()
    profiles = (a.profile,) if a.profile else ("fast", "accurate")
    for profile in profiles:
        if profile in gates["profiles"]:
            print(profile, "frozen at", gates["profiles"][profile]["frozen_at"])
            continue
        p = propose(runs, profile)
        print(profile, "proposal:", None if p is None else {k: (v["pcc_min"], v["nrmse_max"]) for k, v in p["stages"].items()})
        if p is not None and not a.check:
            gates["profiles"][profile] = p
    if not a.check:
        GATES.write_text(json.dumps(gates, indent=1) + "\n")
    freeze_e2e(a.check, profiles)


if __name__ == "__main__":
    main()
