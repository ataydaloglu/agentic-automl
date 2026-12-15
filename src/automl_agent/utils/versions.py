"""Record the Python and library versions a result was produced with."""
import platform
from importlib.metadata import PackageNotFoundError, version

PACKAGES = ["numpy", "pandas", "scikit-learn", "xgboost"]


def library_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "not installed"
    return out
