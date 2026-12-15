"""Pins. Code: VictorButoi/FleXray (MIT). Weights: VictorButoi/flexray, CC-BY-NC-4.0, research use only."""
import hashlib
import os
from pathlib import Path

CODE_REPO = "https://github.com/VictorButoi/FleXray"
CODE_COMMIT = "064c89064e079a389de18d6566cea7361d0ef100"
FLEXRAY_PACKAGE_VERSION = "1.0.2"
WEIGHTS_REPO = "VictorButoi/flexray"
WEIGHTS_REVISION = "6b63ddf09cfdff99aea494e3738cf243a4e22cdb"
WEIGHTS_LICENSE = "cc-by-nc-4.0"
FLAGSHIP = "flux0375"
MEMBERS = ("flux0375", "flux000", "flux025", "flux050", "flux075")   # ensemble.json order
SHARED_SHA256 = {
    "config.yml": "7c7d52b2404d5e3cb5347036feac994ab8b8a18dd6bef5cfa47b749077af727a",
    "label_schema.json": "6f60e2369859b7e17e275c04394c9ec33ac194a8118111577886b1c7fd3cf9f5",
    "preprocessing.json": "5994ede07dc359e7fd62215ed1e97b811360fccacb6327bd91b6def439926155",
}
MODEL_SHA256 = {
    "flux0375": "716ce3a8fb2a6abe22b2f2188fd596ddc4642b273fb0d336d629448154fc6d24",
    "flux000": "921ffc5d146882b5912a4930c393ef540bc9f511bd0a0a4191fe10c3d951eaee",
    "flux025": "ba738a88f2473f3df11080f2106e577c475a40c351fb66c1410da25424cbf9f4",
    "flux050": "ebf580d17ad55c6316698e293837a11540c98dee07583812fe77690affed3edd",
    "flux075": "177a0bbc27d350c6a47de355b075a113882f5fb3fcd6d0e1314d7adf54821a5c",
}
MEMBER_FILES = ("model.safetensors", "config.yml", "label_schema.json", "preprocessing.json")


def weights_dir() -> Path:
    """FLEXRAY_WEIGHTS_DIR, else a sibling data/flexray-weights of the repo (development), else ~/.cache."""
    if os.environ.get("FLEXRAY_WEIGHTS_DIR"):
        return Path(os.environ["FLEXRAY_WEIGHTS_DIR"])
    dev = Path(__file__).resolve().parents[3] / "data" / "flexray-weights"
    return dev if dev.is_dir() else Path.home() / ".cache" / "tt_flexray" / WEIGHTS_REVISION


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_sha256(member: str, filename: str) -> str:
    return MODEL_SHA256[member] if filename == "model.safetensors" else SHARED_SHA256[filename]


def member_dir(member: str, root: Path = None, check: bool = True) -> Path:
    """Local bundle directory of one member; with check, every file's sha256 must match the pin."""
    d = (root or weights_dir()) / "members" / member
    if check:
        for f in MEMBER_FILES:
            got = sha256(d / f)
            if got != expected_sha256(member, f):
                raise ValueError(f"{d / f}: sha256 {got} != pinned {expected_sha256(member, f)}")
    return d
