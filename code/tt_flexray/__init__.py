"""FleXray (MIT CSAIL) X-ray anatomy segmentation on Tenstorrent.

`FleXray` and `FleXrayOutput` load on first access, so importing the package imports no torch."""
__version__ = "0.2.1"
PACKAGE_REPO = "1c99/flexray-p150"

__all__ = ["FleXray", "FleXrayOutput", "PACKAGE_REPO", "__version__"]


def __getattr__(name: str):
    if name in ("FleXray", "FleXrayOutput"):
        from tt_flexray import api

        return getattr(api, name)
    raise AttributeError(f"module 'tt_flexray' has no attribute {name!r}")
