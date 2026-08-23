# Unsupervised Clustering of Visual Styles in Tie-Dye Images Using Multiple Feature Representations

## Overview

This repository contains the analysis code for the final manuscript, *Unsupervised Clustering of Visual Styles in Tie-Dye Images Using Multiple Feature Representations*. The final manuscript workflow is implemented by `src/validation_pipeline.py` and `src/validation_config.py`.

The analysis evaluates five independent image-feature representations: colour histograms, colour moments, Histogram of Oriented Gradients (HOG), ResNet18 features, and ResNet50 features. It performs representation-specific normalisation, retains 99% cumulative explained variance with PCA, and applies a common K-means baseline.

## Repository structure

```
.
├── src/
│   ├── validation_config.py       # Final manuscript configuration
│   └── validation_pipeline.py     # Final manuscript analysis workflow
├── scripts/
│   ├── check_environment.py       # Optional environment check
│   └── check_resnet_weights.py    # Optional ResNet checkpoint check
├── requirements.txt               # Direct, pinned requirements
├── requirements-lock.txt          # Exact resolved environment record
├── LICENSE
└── README.md
```

## Analysis workflow

For each of the five representations, handcrafted features use `StandardScaler` and ResNet features use sample-wise L2 normalisation. PCA retains 99% cumulative explained variance before clustering.

The common baseline uses K-means with `K=5`, `random_state=1`, and `n_init=20`. Robustness analyses evaluate K from 3 through 7 and assess random-seed stability over seeds 0–19 using pairwise adjusted Rand indices (ARI). The ResNet representations use the ImageNet V1 weights specified in `src/validation_config.py`.

## Installation

Use a Python environment compatible with the pinned packages, then install the direct requirements:

```bash
python -m pip install -r requirements.txt
```

`requirements-lock.txt` records the resolved environment used for the validation work. The optional checks can be run as follows:

```bash
python scripts/check_environment.py
python scripts/check_resnet_weights.py
```

`check_environment.py` verifies the recorded macOS arm64 validation environment and is not required for running the analysis on other compatible platforms.

The ResNet weight check may download the approved torchvision checkpoints if they are not already available locally.

## Data preparation

The pipeline expects the original image files in `data/final_cropped_240/` relative to the repository root. It requires exactly 240 valid `.jpg`, `.jpeg`, or `.png` files and processes them in lexicographic filename order.

The full tie-dye image dataset is not included and is not publicly available because of third-party restrictions associated with the source collection. Access to the original image dataset is required to reproduce the numerical results; cloning this repository alone is insufficient.

## Running the baseline analysis

After preparing the data directory, run:

```bash
python src/validation_pipeline.py full
```

This extracts the five feature representations, applies normalisation and PCA, and writes the K=5 baseline outputs under `outputs/`.

## Running the robustness analyses

Run the baseline analysis first, then run:

```bash
python src/validation_pipeline.py robustness
```

This uses the baseline PCA features to produce K-sensitivity results for K=3–7 and seed-stability results for seeds 0–19, including pairwise ARI values.

## Data availability

The full image dataset is not publicly available because of third-party restrictions associated with the source collection. The repository provides the final analysis code and environment records, but access to the original image dataset is necessary for numerical reproduction.

## License

This code is released under the [MIT License](LICENSE).
