"""Stage 1C ResNet V1 checkpoint and synthetic-output verification."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from torch import nn
from torchvision.models import (
    ResNet18_Weights,
    ResNet50_Weights,
    resnet18,
    resnet50,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(name: str, constructor, weights, expected_dim: int) -> dict[str, object]:
    # Passing this enum to the constructor downloads only the approved
    # torchvision checkpoint when it is not already in TORCH_HOME.
    model = constructor(weights=weights)
    model.fc = nn.Identity()
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros((1, 3, 224, 224), dtype=torch.float32))
    if tuple(output.shape) != (1, expected_dim):
        raise RuntimeError(f"{name} output shape {tuple(output.shape)} != (1, {expected_dim})")

    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    if not checkpoint.is_file():
        raise RuntimeError(f"{name} checkpoint not found: {checkpoint}")
    return {
        "representation": name,
        "weight_enum": f"{weights.__class__.__name__}.{weights.name}",
        "url": weights.url,
        "checkpoint_filename": checkpoint.name,
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": sha256(checkpoint),
        "synthetic_input_shape": [1, 3, 224, 224],
        "synthetic_output_shape": list(output.shape),
        "device": "cpu",
    }


def main() -> None:
    if torch.backends.mps.is_available():
        # CPU is nevertheless used explicitly below for the recovered run.
        pass
    result = {
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "results": [
            verify("ResNet18", resnet18, ResNet18_Weights.IMAGENET1K_V1, 512),
            verify("ResNet50", resnet50, ResNet50_Weights.IMAGENET1K_V1, 2048),
        ],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
