#!/usr/bin/env python3
"""Perform PCA on OthelloGPT linear probes and visualize with board grid connections."""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from pathlib import Path
import sys
import torch


def load_pth_to_numpy(file_path):
    """
    Load a .pth file and convert PyTorch tensors to NumPy arrays.
    
    Args:
        file_path: Path to the .pth file
        
    Returns:
        np.ndarray: NumPy array (removes batch dimension if present)
    """
    # Load the .pth file
    data = torch.load(file_path, map_location='cpu')
    
    # Convert to numpy
    if isinstance(data, torch.Tensor):
        # If it's a single tensor, convert directly (detach first if it requires grad)
        data = data.detach().numpy()
    elif isinstance(data, dict):
        # If it's a dictionary, take the first tensor value
        # (assuming it contains the probe data)
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                data = value.detach().numpy()
                break
    else:
        raise ValueError(f"Unexpected data type in .pth file: {type(data)}")
    
    # Shape: (1, 512, 8, 8, 3) -> remove batch dimension -> (512, 8, 8, 3)
    if len(data.shape) == 5:
        data = data.squeeze(0)  # Remove batch dimension
    return data


def load_probes(file_path):
    """Load the probe data from .npy or .pth file."""
    file_path = Path(file_path)
    if file_path.suffix == '.pth':
        data = load_pth_to_numpy(file_path)
    else:
        data = np.load(file_path)
        # Shape: (1, 512, 8, 8, 3) -> remove batch dimension -> (512, 8, 8, 3)
        if len(data.shape) == 5:
            data = data.squeeze(0)  # Remove batch dimension
    return data


def extract_probe_type(data, probe_idx):
    """
    Extract a specific probe type and reshape for PCA.
    
    Args:
        data: array of shape (512, 8, 8, 3)
        probe_idx: 0=mine, 1=yours, 2=empty, or None for all
        
    Returns:
        array of shape (64, 512) - 64 board positions, 512 features each
    """
    # Extract probe type: (512, 8, 8)
    probes = data[:, :, :, probe_idx]
    # Transpose to (8, 8, 512) then reshape to (64, 512)
    probes = probes.transpose(1, 2, 0)  # (8, 8, 512)
    probes = probes.reshape(-1, probes.shape[-1])  # (64, 512)
    return probes


def extract_all_probes_concatenated(data):
    """
    Extract all probe types concatenated along feature dimension.
    
    Args:
        data: array of shape (512, 8, 8, 3)
        
    Returns:
        array of shape (64, 1536) - 64 board positions, 1536 features (512×3)
    """
    # Extract all three probe types: (512, 8, 8, 3)
    # Reshape to (8, 8, 512, 3)
    probes_all = data.transpose(1, 2, 0, 3)  # (8, 8, 512, 3)
    # Reshape to (64, 512, 3) then flatten last two dims to (64, 1536)
    probes_all = probes_all.reshape(-1, probes_all.shape[2] * probes_all.shape[3])  # (64, 1536)
    return probes_all


def extract_all_probes_averaged(data):
    """
    Extract all probe types averaged.
    
    Args:
        data: array of shape (512, 8, 8, 3)
        
    Returns:
        array of shape (64, 512) - 64 board positions, 512 features (average across 3 types)
    """
    # Extract all three probe types: (512, 8, 8, 3)
    # Average across the last dimension: (512, 8, 8)
    probes_avg = data.mean(axis=3)  # (512, 8, 8)
    # Transpose to (8, 8, 512) then reshape to (64, 512)
    probes_avg = probes_avg.transpose(1, 2, 0)  # (8, 8, 512)
    probes_avg = probes_avg.reshape(-1, probes_avg.shape[-1])  # (64, 512)
    return probes_avg


def get_board_grid_connections(n_rows=8, n_cols=8):
    """
    Get indices for connecting board positions with grid lines.
    
    Returns:
        row_lines: list of lists, each list contains indices for one row
        col_lines: list of lists, each list contains indices for one column
    """
    row_lines = []
    col_lines = []
    
    # Row connections (horizontal lines)
    for row in range(n_rows):
        row_indices = [row * n_cols + col for col in range(n_cols)]
        row_lines.append(row_indices)
    
    # Column connections (vertical lines)
    for col in range(n_cols):
        col_indices = [row * n_cols + col for row in range(n_rows)]
        col_lines.append(col_indices)
    
    return row_lines, col_lines


def get_row_colors(n_rows=8):
    """Generate different shades of blue for rows."""
    # Create shades from light to dark blue
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, n_rows))
    return colors


def get_col_colors(n_cols=8):
    """Generate different shades of red/coral for columns."""
    # Create shades from light to dark coral/red
    colors = plt.cm.Reds(np.linspace(0.4, 0.9, n_cols))
    return colors


def plot_pca_2d(pca_data, probe_name, layer_name, output_file=None):
    """Plot 2D PCA with board grid connections."""
    row_lines, col_lines = get_board_grid_connections()
    row_colors = get_row_colors()
    col_colors = get_col_colors()
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Plot points
    ax.scatter(pca_data[:, 0], pca_data[:, 1], s=100, alpha=0.6, c='gray', edgecolors='black', linewidth=1, label='Board positions')
    
    # Draw row lines (horizontal) - different shade for each row
    for i, row_indices in enumerate(row_lines):
        row_coords = pca_data[row_indices]
        ax.plot(row_coords[:, 0], row_coords[:, 1], color=row_colors[i], alpha=0.6, linewidth=1.5, label=f'Row {i}')
    
    # Draw column lines (vertical) - different shade for each column
    for i, col_indices in enumerate(col_lines):
        col_coords = pca_data[col_indices]
        ax.plot(col_coords[:, 0], col_coords[:, 1], color=col_colors[i], alpha=0.6, linewidth=1.5, label=f'Column {i}')
    
    # Annotate board positions
    for i, (x, y) in enumerate(pca_data):
        row = i // 8
        col = i % 8
        ax.annotate(f'({row},{col})', (x, y), fontsize=9, alpha=0.9, 
                    ha='center', va='bottom', weight='bold')
    
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title(f'{layer_name}: 2D PCA of {probe_name} Probes (with board grid)')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    ax.legend(loc='best', fontsize=8)
    
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved 2D plot to {output_file}")
    
    return fig


def plot_pca_3d(pca_data, probe_name, layer_name, output_file=None):
    """Plot 3D PCA with board grid connections."""
    row_lines, col_lines = get_board_grid_connections()
    row_colors = get_row_colors()
    col_colors = get_col_colors()
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot points
    ax.scatter(pca_data[:, 0], pca_data[:, 1], pca_data[:, 2], 
               s=100, alpha=0.6, c='gray', edgecolors='black', linewidth=1, label='Board positions')
    
    # Draw row lines (horizontal) - different shade for each row
    for i, row_indices in enumerate(row_lines):
        row_coords = pca_data[row_indices]
        ax.plot(row_coords[:, 0], row_coords[:, 1], row_coords[:, 2], 
                color=row_colors[i], alpha=0.6, linewidth=1.5, label=f'Row {i}')
    
    # Draw column lines (vertical) - different shade for each column
    for i, col_indices in enumerate(col_lines):
        col_coords = pca_data[col_indices]
        ax.plot(col_coords[:, 0], col_coords[:, 1], col_coords[:, 2], 
                color=col_colors[i], alpha=0.6, linewidth=1.5, label=f'Column {i}')
    
    # Annotate board positions (for 3D, annotations are trickier but we'll add them)
    for i, (x, y, z) in enumerate(pca_data):
        row = i // 8
        col = i % 8
        ax.text(x, y, z, f'({row},{col})', fontsize=8, alpha=0.9)
    
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_zlabel('PC3')
    ax.set_title(f'{layer_name}: 3D PCA of {probe_name} Probes (with board grid)')
    ax.legend(loc='best', fontsize=8)
    
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved 3D plot to {output_file}")
    
    return fig


def process_file(data_file):
    """Process a single probe file and generate all visualizations."""
    data_path = Path(data_file)
    if not data_path.exists():
        print(f"Error: {data_file} not found. Skipping...")
        return
    
    # Extract layer name from filename (remove extension)
    layer_name = data_path.stem
    
    # Create output directory for this layer
    output_dir = Path(layer_name)
    output_dir.mkdir(exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Processing: {data_file}")
    print(f"{'='*60}")
    print(f"Loading {data_file}...")
    data = load_probes(data_file)
    print(f"Data shape: {data.shape}")
    print(f"Layer name: {layer_name}")
    print(f"Output directory: {output_dir}/")
    
    # Probe type names
    probe_names = {0: "mine", 1: "yours", 2: "empty"}
    
    # Process each probe type individually
    for probe_idx, probe_name in probe_names.items():
        print(f"\nProcessing {probe_name} probes...")
        
        # Extract probe type
        probes = extract_probe_type(data, probe_idx)
        print(f"  Probe shape: {probes.shape} (64 board positions × 512 features)")
        
        # Perform PCA for 2D visualization
        pca_2d = PCA(n_components=2)
        pca_data_2d = pca_2d.fit_transform(probes)
        explained_variance_2d = pca_2d.explained_variance_ratio_
        print(f"  2D PCA explained variance: {explained_variance_2d[0]:.3f}, {explained_variance_2d[1]:.3f}")
        print(f"  Total variance explained (2D): {explained_variance_2d.sum():.3f}")
        
        # Perform PCA for 3D visualization
        pca_3d = PCA(n_components=3)
        pca_data_3d = pca_3d.fit_transform(probes)
        explained_variance_3d = pca_3d.explained_variance_ratio_
        print(f"  3D PCA explained variance: {explained_variance_3d[0]:.3f}, {explained_variance_3d[1]:.3f}, {explained_variance_3d[2]:.3f}")
        print(f"  Total variance explained (3D): {explained_variance_3d.sum():.3f}")
        
        # Plot 2D
        output_2d = output_dir / f"{layer_name}_pca_2d_{probe_name}.png"
        plot_pca_2d(pca_data_2d, probe_name, layer_name, str(output_2d))
        
        # Plot 3D
        output_3d = output_dir / f"{layer_name}_pca_3d_{probe_name}.png"
        plot_pca_3d(pca_data_3d, probe_name, layer_name, str(output_3d))
    
    # Process concatenated probes
    print(f"\nProcessing concatenated probes (all three types)...")
    probes_concat = extract_all_probes_concatenated(data)
    print(f"  Probe shape: {probes_concat.shape} (64 board positions × 1536 features)")
    
    # Perform PCA for 2D visualization
    pca_2d = PCA(n_components=2)
    pca_data_2d = pca_2d.fit_transform(probes_concat)
    explained_variance_2d = pca_2d.explained_variance_ratio_
    print(f"  2D PCA explained variance: {explained_variance_2d[0]:.3f}, {explained_variance_2d[1]:.3f}")
    print(f"  Total variance explained (2D): {explained_variance_2d.sum():.3f}")
    
    # Perform PCA for 3D visualization
    pca_3d = PCA(n_components=3)
    pca_data_3d = pca_3d.fit_transform(probes_concat)
    explained_variance_3d = pca_3d.explained_variance_ratio_
    print(f"  3D PCA explained variance: {explained_variance_3d[0]:.3f}, {explained_variance_3d[1]:.3f}, {explained_variance_3d[2]:.3f}")
    print(f"  Total variance explained (3D): {explained_variance_3d.sum():.3f}")
    
    # Plot 2D
    output_2d = output_dir / f"{layer_name}_pca_2d_concatenated.png"
    plot_pca_2d(pca_data_2d, "concatenated", layer_name, str(output_2d))
    
    # Plot 3D
    output_3d = output_dir / f"{layer_name}_pca_3d_concatenated.png"
    plot_pca_3d(pca_data_3d, "concatenated", layer_name, str(output_3d))
    
    # Process averaged probes
    print(f"\nProcessing averaged probes (average of all three types)...")
    probes_avg = extract_all_probes_averaged(data)
    print(f"  Probe shape: {probes_avg.shape} (64 board positions × 512 features)")
    
    # Perform PCA for 2D visualization
    pca_2d = PCA(n_components=2)
    pca_data_2d = pca_2d.fit_transform(probes_avg)
    explained_variance_2d = pca_2d.explained_variance_ratio_
    print(f"  2D PCA explained variance: {explained_variance_2d[0]:.3f}, {explained_variance_2d[1]:.3f}")
    print(f"  Total variance explained (2D): {explained_variance_2d.sum():.3f}")
    
    # Perform PCA for 3D visualization
    pca_3d = PCA(n_components=3)
    pca_data_3d = pca_3d.fit_transform(probes_avg)
    explained_variance_3d = pca_3d.explained_variance_ratio_
    print(f"  3D PCA explained variance: {explained_variance_3d[0]:.3f}, {explained_variance_3d[1]:.3f}, {explained_variance_3d[2]:.3f}")
    print(f"  Total variance explained (3D): {explained_variance_3d.sum():.3f}")
    
    # Plot 2D
    output_2d = output_dir / f"{layer_name}_pca_2d_averaged.png"
    plot_pca_2d(pca_data_2d, "averaged", layer_name, str(output_2d))
    
    # Plot 3D
    output_3d = output_dir / f"{layer_name}_pca_3d_averaged.png"
    plot_pca_3d(pca_data_3d, "averaged", layer_name, str(output_3d))
    
    print(f"\nAll visualizations complete for {layer_name}!")
    plt.close('all')  # Close all figures to free memory
    for probe_idx, probe_name in probe_names.items():
        print(f"\nProcessing {probe_name} probes...")
        
        # Extract probe type
        probes = extract_probe_type(data, probe_idx)
        print(f"  Probe shape: {probes.shape} (64 board positions × 512 features)")
        
        # Perform PCA for 2D visualization
        pca_2d = PCA(n_components=2)
        pca_data_2d = pca_2d.fit_transform(probes)
        explained_variance_2d = pca_2d.explained_variance_ratio_
        print(f"  2D PCA explained variance: {explained_variance_2d[0]:.3f}, {explained_variance_2d[1]:.3f}")
        print(f"  Total variance explained (2D): {explained_variance_2d.sum():.3f}")
        
        # Perform PCA for 3D visualization
        pca_3d = PCA(n_components=3)
        pca_data_3d = pca_3d.fit_transform(probes)
        explained_variance_3d = pca_3d.explained_variance_ratio_
        print(f"  3D PCA explained variance: {explained_variance_3d[0]:.3f}, {explained_variance_3d[1]:.3f}, {explained_variance_3d[2]:.3f}")
        print(f"  Total variance explained (3D): {explained_variance_3d.sum():.3f}")
        
        # Plot 2D
        output_2d = output_dir / f"{layer_name}_pca_2d_{probe_name}.png"
        plot_pca_2d(pca_data_2d, probe_name, layer_name, str(output_2d))
        
        # Plot 3D
        output_3d = output_dir / f"{layer_name}_pca_3d_{probe_name}.png"
        plot_pca_3d(pca_data_3d, probe_name, layer_name, str(output_3d))
    
    # Process concatenated probes
    print(f"\nProcessing concatenated probes (all three types)...")
    probes_concat = extract_all_probes_concatenated(data)
    print(f"  Probe shape: {probes_concat.shape} (64 board positions × 1536 features)")
    
    # Perform PCA for 2D visualization
    pca_2d = PCA(n_components=2)
    pca_data_2d = pca_2d.fit_transform(probes_concat)
    explained_variance_2d = pca_2d.explained_variance_ratio_
    print(f"  2D PCA explained variance: {explained_variance_2d[0]:.3f}, {explained_variance_2d[1]:.3f}")
    print(f"  Total variance explained (2D): {explained_variance_2d.sum():.3f}")
    
    # Perform PCA for 3D visualization
    pca_3d = PCA(n_components=3)
    pca_data_3d = pca_3d.fit_transform(probes_concat)
    explained_variance_3d = pca_3d.explained_variance_ratio_
    print(f"  3D PCA explained variance: {explained_variance_3d[0]:.3f}, {explained_variance_3d[1]:.3f}, {explained_variance_3d[2]:.3f}")
    print(f"  Total variance explained (3D): {explained_variance_3d.sum():.3f}")
    
    # Plot 2D
    output_2d = output_dir / f"{layer_name}_pca_2d_concatenated.png"
    plot_pca_2d(pca_data_2d, "concatenated", layer_name, str(output_2d))
    
    # Plot 3D
    output_3d = output_dir / f"{layer_name}_pca_3d_concatenated.png"
    plot_pca_3d(pca_data_3d, "concatenated", layer_name, str(output_3d))
    
    # Process averaged probes
    print(f"\nProcessing averaged probes (average of all three types)...")
    probes_avg = extract_all_probes_averaged(data)
    print(f"  Probe shape: {probes_avg.shape} (64 board positions × 512 features)")
    
    # Perform PCA for 2D visualization
    pca_2d = PCA(n_components=2)
    pca_data_2d = pca_2d.fit_transform(probes_avg)
    explained_variance_2d = pca_2d.explained_variance_ratio_
    print(f"  2D PCA explained variance: {explained_variance_2d[0]:.3f}, {explained_variance_2d[1]:.3f}")
    print(f"  Total variance explained (2D): {explained_variance_2d.sum():.3f}")
    
    # Perform PCA for 3D visualization
    pca_3d = PCA(n_components=3)
    pca_data_3d = pca_3d.fit_transform(probes_avg)
    explained_variance_3d = pca_3d.explained_variance_ratio_
    print(f"  3D PCA explained variance: {explained_variance_3d[0]:.3f}, {explained_variance_3d[1]:.3f}, {explained_variance_3d[2]:.3f}")
    print(f"  Total variance explained (3D): {explained_variance_3d.sum():.3f}")
    
    # Plot 2D
    output_2d = output_dir / f"{layer_name}_pca_2d_averaged.png"
    plot_pca_2d(pca_data_2d, "averaged", layer_name, str(output_2d))
    
    # Plot 3D
    output_3d = output_dir / f"{layer_name}_pca_3d_averaged.png"
    plot_pca_3d(pca_data_3d, "averaged", layer_name, str(output_3d))
    
    print(f"\nAll visualizations complete for {layer_name}!")
    plt.close('all')  # Close all figures to free memory


def main():
    # Get input files from command line arguments or use default
    if len(sys.argv) > 1:
        data_files = sys.argv[1:]  # All arguments are input files
    else:
        # Default to .npy file for backwards compatibility
        data_files = ["resid_5_linear.npy"]
        if not Path(data_files[0]).exists():
            data_files = ["resid_5linear.npy"]  # Try alternative name
    
    print(f"Processing {len(data_files)} file(s)...")
    
    # Process each file
    for data_file in data_files:
        process_file(data_file)
    
    print(f"\n{'='*60}")
    print(f"All files processed!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

