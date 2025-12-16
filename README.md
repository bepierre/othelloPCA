# PCA Visualization of OthelloGPT Linear Probes

This repository contains scripts for visualizing linear probe representations from OthelloGPT using Principal Component Analysis (PCA).

## Overview

We replicate the PCA visualization approach from [Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task](https://arxiv.org/abs/2210.13382) (Kenneth Li, Aspen K. Hopkins, David Bau, Fernanda Viégas, Hanspeter Pfister, Martin Wattenberg, 2022), but apply it to the linear probes described in [Emergent Linear Representations in World Models of Self-Supervised Sequence Models](https://arxiv.org/abs/2309.00941) (Neel Nanda, Andrew Lee, Martin Wattenberg, 2023).

## Linear Probes

The linear probes used here predict board state information (mine, yours, empty) for each position on the 8×8 Othello board from the model's hidden states. Each probe outputs probabilities for three classes at each of 64 board positions.

## PCA Visualizations

We perform PCA dimensionality reduction (to 2D and 3D) on the probe representations and visualize them with board grid connections.

**Example: 2D PCA of concatenated probes from layer 7**

![2D PCA of concatenated probes](resid_7_linear/resid_7_linear_pca_2d_concatenated.png)

- **Individual probe types**: Separate PCA for each probe type (mine, yours, empty)
- **Averaged probes**: PCA on the average across all three probe types
- **Concatenated probes**: PCA on all three probe types concatenated along the feature dimension (1536 features total: 512×3)


## Usage

### Process a single probe file:
```bash
python pca_probes.py resid_5_linear.pth
```

### Process multiple probe files:
```bash
python pca_probes.py resid_4_linear.pth resid_5_linear.pth resid_6_linear.pth
```

### Input Formats
- `.pth` files (PyTorch tensors)
- `.npy` files (NumPy arrays)

Expected shape: `(1, 512, 8, 8, 3)` or `(512, 8, 8, 3)` where:
- 512: feature dimension
- 8×8: board positions
- 3: probe types (mine, yours, empty)

## Output

For each input file, the script creates a folder named after the layer (e.g., `resid_5_linear/`) containing:

- `{layer}_pca_2d_mine.png`
- `{layer}_pca_3d_mine.png`
- `{layer}_pca_2d_yours.png`
- `{layer}_pca_3d_yours.png`
- `{layer}_pca_2d_empty.png`
- `{layer}_pca_3d_empty.png`
- `{layer}_pca_2d_concatenated.png`
- `{layer}_pca_3d_concatenated.png`
- `{layer}_pca_2d_averaged.png`
- `{layer}_pca_3d_averaged.png`

Each plot includes the layer name in both the filename and the figure title.


