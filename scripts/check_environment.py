"""Stage 1B import, version, and native-architecture check.

This script imports required modules only.  It does not instantiate models,
download weights, read experimental images, or run numerical analysis.
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys


DIRECT_PINS = {
    "numpy": "2.2.6",
    "pandas": "3.0.3",
    "Pillow": "12.3.0",
    "scipy": "1.17.1",
    "scikit-image": "0.25.0",
    "scikit-learn": "1.9.0",
    "matplotlib": "3.10.9",
    "torch": "2.12.0",
    "torchvision": "0.27.0",
    "umap-learn": "0.5.12",
    "joblib": "1.5.2",
}


def require_version(distribution: str, expected: str) -> str:
    actual = importlib.metadata.version(distribution)
    if actual != expected:
        raise RuntimeError(
            f"{distribution} version mismatch: expected {expected}, got {actual}"
        )
    return actual


def main() -> None:
    import joblib
    import matplotlib
    import numpy
    import pandas
    import PIL
    import scipy
    import skimage
    import sklearn
    import torch
    import torchvision
    import umap

    machine = platform.machine()
    if machine != "arm64":
        raise RuntimeError(f"Python is not executing natively as arm64: {machine}")

    print("CHECK: PASS")
    print(f"python_executable={sys.executable}")
    print(f"python_version={platform.python_version()}")
    print(f"sys_version={sys.version.replace(chr(10), ' ')}")
    print(f"platform={platform.platform()}")
    print(f"machine={machine}")
    print("torch_torchvision_import=PASS")
    print(f"torch_mps_available={torch.backends.mps.is_available()}")
    print(f"torch_cpu_available={True}")

    modules = {
        "numpy": numpy,
        "pandas": pandas,
        "Pillow": PIL,
        "scipy": scipy,
        "scikit-image": skimage,
        "scikit-learn": sklearn,
        "matplotlib": matplotlib,
        "torch": torch,
        "torchvision": torchvision,
        "umap-learn": umap,
        "joblib": joblib,
    }
    for distribution, expected in DIRECT_PINS.items():
        actual = require_version(distribution, expected)
        module_version = getattr(modules[distribution], "__version__", "unavailable")
        print(f"{distribution}={actual} module_version={module_version}")


if __name__ == "__main__":
    main()
