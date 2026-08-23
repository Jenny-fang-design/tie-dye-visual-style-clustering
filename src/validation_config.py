"""Immutable settings for the primary recovered compatibility run."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "final_cropped_240"
OUTPUTS = PROJECT_ROOT / "outputs"
REPRESENTATIONS = ("Color_Hist", "Color_Moments", "HOG", "ResNet18", "ResNet50")
RAW_DIMS = {"Color_Hist": 54, "Color_Moments": 9, "HOG": 512, "ResNet18": 512, "ResNet50": 2048}
BASELINE_K = 5
RANDOM_STATE = 1
N_INIT = 20
K_VALUES = (3, 4, 5, 6, 7)
SEEDS = tuple(range(20))
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
RESNET_WEIGHTS = {
    "ResNet18": "ResNet18_Weights.IMAGENET1K_V1",
    "ResNet50": "ResNet50_Weights.IMAGENET1K_V1",
}
