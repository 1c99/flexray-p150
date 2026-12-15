"""Where a device run ran: the ttsim simulator (TT_METAL_SIMULATOR set) or a p150. Every device record carries it."""
import os
from typing import Mapping, Optional


def on_simulator(env: Optional[Mapping[str, str]] = None) -> bool:
    return bool((os.environ if env is None else env).get("TT_METAL_SIMULATOR"))


def backend_label(env: Optional[Mapping[str, str]] = None) -> str:
    return "tt (ttsim)" if on_simulator(env) else "tt (p150)"


def wall_label(env: Optional[Mapping[str, str]] = None) -> str:
    if on_simulator(env):
        return "sim wall-clock times on ttsim, not hardware speed"
    return "p150 wall-clock times; the first call of a process includes kernel compile"
