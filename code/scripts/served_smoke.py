#!/usr/bin/env python3
"""Server smoke on a private port: starts the tt server through speed.served (refuses a port that already answers,
fails if its own child exits, always stops the server), then runs server/smoke_test.py against it. Start it from a
process that has not opened the device.

    python3 code/scripts/served_smoke.py --port 20301 --profile fast --out smoke.json --log smoke.server.log
"""
import argparse
import sys
from pathlib import Path

from tt_flexray import speed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tt_flexray" / "server"))
import smoke_test  # noqa: E402


def main(argv=None, served=speed.served, smoke=smoke_test.main):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--wait", type=float, default=1800.0, help="seconds for the server to report /health ok")
    a = ap.parse_args(argv)
    with a.log.open("w") as log:
        try:
            with served(a.port, {"FLEXRAY_PROFILE": a.profile}, wait_s=a.wait, log=log) as base:
                return smoke(["--url", base, "--wait", "60", "--expect-backend", "tt", "--profile", a.profile,
                              "--out", str(a.out)])
        except (RuntimeError, ValueError) as e:
            print(f"FAIL flexray-p150: {e}")
            return 1


if __name__ == "__main__":
    sys.exit(main())
