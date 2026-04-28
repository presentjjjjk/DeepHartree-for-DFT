import os
import sys
import torch
import numpy as np
import ase.io
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import umap

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENERGY_BARRIER_DIR = os.path.join(SCRIPT_DIR, "..", "energy_barrier")
sys.path.insert(0, ENERGY_BARRIER_DIR)

from read_model import load_best_model
from utils import build_edge_index


def fps_sampling(data, num_samples):
    """
    Standard Farthest Point Sampling algorithm directly implemented on Numpy arrays.
    data: shape (N, D)
    """
    N = data.shape[0]
    samples = np.zeros(num_samples, dtype=int)
    distance = np.ones(N) * 1e10

    farthest = 0

    print(f"Starting FPS to select {num_samples} out of {N} structures...")
    for i in tqdm(range(num_samples), desc="FPS"):
        samples[i] = farthest
        selected_pt = data[farthest:farthest+1] # [1, D]
        dist = np.sum((data - selected_pt) ** 2, axis=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = np.argmax(distance)

    return samples

def extract_features(model, traj_path, device):
    """
    Extracts sum-pooled node features from DeepHartree model
    using empty grid inputs.
    """
    print(f"Loading trajectory: {traj_path}")
    if not os.path.exists(traj_path):
        raise FileNotFoundError(f"Trajectory {traj_path} not found.")
    traj = ase.io.read(traj_path, index=':')
    total_frames = len(traj)
    print(f"Total frames to process: {total_frames}")

    feat_list = []
    def hook_fn(module, input, output):
        s = output[0]  # [num_nodes, in_channels]
        feat_list.append(s.sum(dim=0).detach().cpu().numpy())

    handle = model.layers[-1].register_forward_hook(hook_fn)

    dummy_grid_coords = torch.empty((0, 3), dtype=torch.float32, device=device)
    dummy_grid_edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
    dummy_grid_batch = torch.empty((0,), dtype=torch.long, device=device)

    global_features = []

    print("Extracting features frame by frame...")
    for atoms in tqdm(traj, desc="Forward Pass"):
        x = torch.tensor(atoms.get_positions(), dtype=torch.float32, device=device) * 1.889726125
        Z = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long, device=device).unsqueeze(-1)

        h_0e = Z.float()
        input_channels = model.in_channels
        h_0o = torch.zeros(Z.shape[0], input_channels, dtype=torch.float32, device=device)
        h_high = []
        for l in range(1, 5):
            h_high.append(torch.zeros(Z.shape[0], (2*l+1) * (input_channels//(2*l+1)), dtype=torch.float32, device=device))
            h_high.append(torch.zeros(Z.shape[0], (2*l+1) * (input_channels//(2*l+1)), dtype=torch.float32, device=device))
        h = torch.cat([h_0e, h_0o] + h_high, dim=-1)

        r_cut = model.r_cut
        edge_index = build_edge_index(x, r_cut)
        node_batch = torch.zeros(Z.shape[0], dtype=torch.long, device=device)

        feat_list.clear()
        with torch.no_grad():
            _ = model(h, x, edge_index, dummy_grid_coords, dummy_grid_edge_index, node_batch, dummy_grid_batch)

        global_features.append(feat_list[0])

    handle.remove()
    return np.array(global_features), traj

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=os.path.join(ENERGY_BARRIER_DIR, "best_model.pth"), help="Path to best_model.pth")
    parser.add_argument("--traj", type=str, default=os.path.join(SCRIPT_DIR, "results_CCO", "nve_production.traj"), help="Path to input trajectory")
    parser.add_argument("--nsamples", type=int, default=500, help="Number of samples to extract via FPS")
    parser.add_argument("--out-png", type=str, default="fps_umap_projection.png")
    parser.add_argument("--out-traj", type=str, default="fps_500_structures.traj")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load model
    print(f"Loading DeepHartree model from {args.model}")
    model = load_best_model(args.model, device=device)

    # 2. Extract features
    features, traj = extract_features(model, args.traj, device)

    # 3. Farthest Point Sampling selection
    fps_indices = fps_sampling(features, int(args.nsamples))

    print(f"Saving selected frames to {args.out_traj}")
    selected_frames = [traj[idx] for idx in fps_indices]
    ase.io.write(args.out_traj, selected_frames)

    print(f"Selected frames completely saved. Sample indices excerpt: {fps_indices[:10]} ...")

    # 4. UMAP Projection for 50000 -> 2D
    print("Running UMAP dimensionality reduction (this will take a minute for large datasets)...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    mapper = reducer.fit(features)
    embedding = mapper.embedding_

    # 5. Publication-quality UMAP plot (AI conference style)
    from scipy.stats import gaussian_kde

    print(f"Plotting results to {args.out_png}")

    # --- Global rcParams for publication quality ---
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11,
        "axes.linewidth": 1.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
    })

    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)

    # --- Density-based coloring for all MD frames ---
    xy = embedding.T  # shape (2, N)
    kde = gaussian_kde(xy)
    density = kde(xy)
    # Sort by density so densest points are drawn on top
    order = np.argsort(density)
    x_all, y_all, c_all = embedding[order, 0], embedding[order, 1], density[order]

    sc = ax.scatter(
        x_all, y_all,
        c=c_all, cmap="viridis", s=6, alpha=0.65,
        edgecolors="none", rasterized=True,
    )

    # --- FPS selected points with glow effect ---
    fps_embedding = embedding[fps_indices]
    # Outer glow ring
    ax.scatter(
        fps_embedding[:, 0], fps_embedding[:, 1],
        s=80, facecolors="none", edgecolors="#E63946", linewidths=1.0, alpha=0.35,
        zorder=3,
    )
    # Core marker
    ax.scatter(
        fps_embedding[:, 0], fps_embedding[:, 1],
        s=28, c="#E63946", edgecolors="white", linewidths=0.5, alpha=0.9,
        zorder=4, label=f"FPS Selected ({args.nsamples})",
    )

    # --- Colorbar ---
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03, aspect=25)
    cbar.set_label("Point Density (KDE)", fontsize=10, labelpad=8)
    cbar.ax.tick_params(labelsize=8, width=0.8, length=3)
    cbar.outline.set_linewidth(0.8)

    # --- Axis styling ---
    ax.set_xlabel("UMAP 1", fontsize=12, labelpad=6)
    ax.set_ylabel("UMAP 2", fontsize=12, labelpad=6)
    ax.tick_params(top=True, right=True, which="both")
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    # --- Legend ---
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#808080',
               markersize=5, alpha=0.6, label=f'MD Frames ({len(features)})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#E63946',
               markeredgecolor='white', markeredgewidth=0.5,
               markersize=7, label=f'FPS Selected ({args.nsamples})'),
    ]
    legend = ax.legend(
        handles=legend_elements, loc="upper right",
        fontsize=9, frameon=True, framealpha=0.85,
        edgecolor="#cccccc", fancybox=False,
        borderpad=0.6, handletextpad=0.5,
    )
    legend.get_frame().set_linewidth(0.6)

    fig.tight_layout()
    fig.savefig(args.out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Process complete! Check out the plot and the traj outputs in your directory.")

if __name__ == "__main__":
    main()
