"""Op table (markdown) from eval/op_inventory.json (scripts/op_inventory.py).

python scripts/profile_summary.py [path]
"""
import json
import sys
from pathlib import Path

p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "eval" / "op_inventory.json"
d = json.loads(p.read_text())
print("| op | count | GFLOP |\n|---|---|---|")
for k, v in d["modules"].items():
    print(f"| {k} | {v['count']} | {v['gflop']} |")
for k, v in d["functional"].items():
    print(f"| {k} | {v} | - |")
print(f"| total | | {d['total_gflop']} |")
