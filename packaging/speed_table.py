"""Write the card's speed rows from packaging/evidence/p150/wavefive-r7-9700x/speed_table.<profile>.json (bench.py --speed-table).

    PYTHONPATH=code .venv/bin/python packaging/speed_table.py               # print the rows
    PYTHONPATH=code .venv/bin/python packaging/speed_table.py --write-card  # put them in tt-model.yaml card.performance
    PYTHONPATH=code .venv/bin/python packaging/speed_table.py --check       # exit 1 if the card differs

A profile without its JSON reads "runs on p150; not yet run". Only rows measured on a p150 show a time. Not shipped.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from tt_flexray import speed  # noqa: E402

EVIDENCE = ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x"
CARD = ROOT / "tt-model.yaml"
BEGIN, END = "<!-- speed-table:begin -->", "<!-- speed-table:end -->"
INDENT = "    "


def tables(evidence: Path) -> dict:
    out = {}
    for p in speed.PROFILES:
        f = evidence / f"speed_table.{p}.json"
        t = json.loads(f.read_text()) if f.is_file() else None
        if t is not None and (t.get("schema") != speed.SCHEMA or t["config"].get("profile") != p):
            raise SystemExit(f"{f}: schema {t.get('schema')!r} profile {t['config'].get('profile')!r}, "
                             f"expected {speed.SCHEMA!r} {p!r}")
        out[p] = t
    return out


def splice(card: str, lines) -> str:
    head, sep, rest = card.partition(INDENT + BEGIN)
    _, sep2, tail = rest.partition(INDENT + END)
    if not sep or not sep2:
        raise SystemExit(f"card: no {BEGIN} ... {END} block")
    body = "".join(f"{INDENT}{line}\n" for line in lines)
    return f"{head}{INDENT}{BEGIN}\n{body}{INDENT}{END}{tail}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--evidence", type=Path, default=EVIDENCE)
    ap.add_argument("--card", type=Path, default=CARD)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write-card", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args()
    lines = speed.render(tables(a.evidence))
    card = a.card.read_text()
    new = splice(card, lines)
    if a.check:
        if new != card:
            print(f"FAIL {a.card.name}: speed rows differ from {a.evidence}; run with --write-card")
            return 1
        print(f"ok   {a.card.name}: speed rows match {a.evidence}")
        return 0
    if a.write_card:
        a.card.write_text(new)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
