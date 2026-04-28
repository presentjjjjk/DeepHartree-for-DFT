import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import torch_scatter
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENERGY_BARRIER_DIR = os.path.join(SCRIPT_DIR, "..", "energy_barrier")
sys.path.insert(0, ENERGY_BARRIER_DIR)

from utils import build_edge_index
from painn import PaiNNLayer, compute_rbf

class DeltaDipoleResidualHead(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.charge_mlp = nn.Sequential(
            nn.Linear(in_channels, 32),
            nn.SiLU(),
            nn.Linear(32, 1)
        )
        self.dipole_mlp = nn.Sequential(
            nn.Linear(in_channels, 32),
            nn.SiLU(),
            nn.Linear(32, in_channels)
        )
        self.v_mix = nn.Linear(in_channels, 1, bias=False)

    def forward(self, s, v, pos, batch):
        delta_q = self.charge_mlp(s)
        q_mean = torch_scatter.scatter_mean(delta_q, batch, dim=0)
        delta_q = delta_q - q_mean[batch]

        dipole_charge = delta_q * pos
        dipole_charge_mol = torch_scatter.scatter_add(dipole_charge, batch, dim=0)

        v_gate = self.dipole_mlp(s)
        v_gated = v * v_gate.unsqueeze(1)
        dipole_local = self.v_mix(v_gated).squeeze(-1)
        dipole_local_mol = torch_scatter.scatter_add(dipole_local, batch, dim=0)

        delta_dipole_total = dipole_charge_mol + dipole_local_mol
        return delta_dipole_total, delta_q

class SmallPaiNN(nn.Module):
    def __init__(self, in_channels=32, num_layers=3, rbf_dim=8, r_cut=8.0):
        super().__init__()
        self.in_channels = in_channels
        self.rbf_dim = rbf_dim
        self.r_cut = r_cut

        self.elem_embedding = nn.Embedding(64, in_channels)

        self.layers = nn.ModuleList([
            PaiNNLayer(in_channels, in_channels, rbf_dim) for _ in range(num_layers)
        ])

        self.dipole_head = DeltaDipoleResidualHead(in_channels)

    def forward(self, z, pos, edge_index, batch):
        s = self.elem_embedding(z)
        v = pos.new_zeros((s.shape[0], self.in_channels, 3))

        src, dst = edge_index
        diff_edges = pos[src] - pos[dst]
        dist_edges = diff_edges.norm(dim=-1, keepdim=True)
        unit_edges = diff_edges / (dist_edges + 1e-8)
        rbf_edges = compute_rbf(dist_edges, self.rbf_dim, self.r_cut)

        device = pos.device
        grid_s = torch.empty((0, self.in_channels), dtype=torch.float32, device=device)
        grid_v = torch.empty((0, self.in_channels, 3), dtype=torch.float32, device=device)
        grid_edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        rbf_grid = torch.empty((0, self.rbf_dim), dtype=torch.float32, device=device)
        dist_grid = torch.empty((0, 1), dtype=torch.float32, device=device)
        unit_grid = torch.empty((0, 3), dtype=torch.float32, device=device)

        for layer in self.layers:
            s, v, _, _ = layer(
                s, v, edge_index, rbf_edges, dist_edges, unit_edges,
                grid_s, grid_v, grid_edge_index, rbf_grid, dist_grid, unit_grid, num_grids=0
            )

        v_transposed = v.transpose(1, 2)
        pred_delta_dipole, delta_q = self.dipole_head(s, v_transposed, pos, batch)

        return pred_delta_dipole, delta_q

def load_dataset(ccsd_npy, baseline_npy, r_cut):
    print(f"[*] Loading CCSD data: {ccsd_npy}")
    print(f"[*] Loading Baseline data: {baseline_npy}")
    raw_data_list = np.load(ccsd_npy, allow_pickle=True).tolist()
    baseline_list = np.load(baseline_npy, allow_pickle=True).tolist()

    dataset = []
    print("Status update.")
    for idx, item in tqdm(enumerate(raw_data_list), total=len(raw_data_list), desc="Processing"):
        if item is None:
            continue

        z = torch.tensor(item['z'], dtype=torch.long)
        pos = torch.tensor(item['pos'], dtype=torch.float32) * 1.889726125

        ccsd_dipole = torch.tensor(item['dipole'], dtype=torch.float32)
        baseline_dipole = torch.tensor(baseline_list[idx], dtype=torch.float32)
        delta_dipole = ccsd_dipole - baseline_dipole # [3]

        edge_index = build_edge_index(pos, r_cut)
        data = Data(x=pos, z=z, dipole=delta_dipole, edge_index=edge_index)
        dataset.append(data)

    return dataset

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Using PaiNN Device: {device}")

    r_cut = 8.0
    ccsd_npy = os.path.join(SCRIPT_DIR, "ccsd_dipole_data_ethanol", "ccsd_dipoles.npy")
    baseline_npy = os.path.join(SCRIPT_DIR, "ccsd_dipole_data_ethanol", "baseline_dipoles.npy")
    dataset = load_dataset(ccsd_npy, baseline_npy, r_cut)

    num_total = len(dataset)
    print(f"[*] Extracted (Delta) samples: {num_total} | Running on Full Dataset")

    train_dataset = dataset
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = SmallPaiNN(in_channels=32, num_layers=3, rbf_dim=8, r_cut=r_cut).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    epochs = 1500
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    best_model_save_path = os.path.join(SCRIPT_DIR, "delta_mu_ethanol.pth")

    train_losses = []
    train_maes = []

    print(f"[*] Training Delta model... (Loss: MSE)")
    progress_bar = tqdm(range(epochs), desc="Epoch")
    for epoch in progress_bar:
        # ------- Train -------
        model.train()
        epoch_loss = 0.0
        epoch_mae = 0.0
        for data in train_loader:
            optimizer.zero_grad()

            z = data.z.to(device)
            pos = data.x.to(device)
            edge_index = data.edge_index.to(device)
            batch = data.batch.to(device)
            target = data.dipole.view(-1, 3).to(device)

            pred_dipole, delta_q = model(z, pos, edge_index, batch)

            loss = F.mse_loss(pred_dipole, target)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * data.num_graphs
            with torch.no_grad():
                mae = F.l1_loss(pred_dipole, target)
                epoch_mae += mae.item() * data.num_graphs

        train_loss = epoch_loss / len(train_dataset)
        train_mae = epoch_mae / len(train_dataset)
        train_losses.append(train_loss)
        train_maes.append(train_mae)

        progress_bar.set_postfix({
            'Tr_MSE': f"{train_loss:.4f}",
            'Tr_MAE': f"{train_mae:.4f}",
            'LR': f"{optimizer.param_groups[0]['lr']:.2e}"
        })

        scheduler.step()

    print(f"\n[+] Training completed Epochs: {epochs}")
    torch.save(model.state_dict(), best_model_save_path)
    print(f"[+] Model saved to: {best_model_save_path}")

    plt.figure(figsize=(8, 6))
    plt.plot(train_maes, label='Train Dipole MAE')
    plt.title('Small PaiNN Delta-Learning (Full Dataset Run)')
    plt.xlabel('Epochs')
    plt.ylabel('MAE (Debye)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('small_painn_mae_full.png')

if __name__ == '__main__':
    main()
