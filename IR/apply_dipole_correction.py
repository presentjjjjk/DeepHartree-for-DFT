import os
import sys
import torch
import numpy as np
import ase.io
from tqdm import tqdm
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENERGY_BARRIER_DIR = os.path.join(SCRIPT_DIR, "..", "energy_barrier")
sys.path.insert(0, ENERGY_BARRIER_DIR)

from utils import build_edge_index
from train_small_painn_delta import SmallPaiNN

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Device: {device}")

    traj_path = os.path.join(SCRIPT_DIR, "results_CCO", "nve_production.traj")
    dipole_traj_path = os.path.join(SCRIPT_DIR, "ANI+MODEL_ethanol.npy")
    model_path = os.path.join(SCRIPT_DIR, "delta_mu_ethanol.pth")
    out_path = os.path.join(SCRIPT_DIR, "ANI+MODEL_CORR_ethanol.npy")
    r_cut = 8.0

    if not os.path.exists(traj_path):
        if os.path.exists("nve_production.traj"):
            traj_path = "nve_production.traj"
        else:
            raise FileNotFoundError(f" MD trajectory not found: {traj_path}")

    print(f"[*] NonSCFCalculator Baseline Dipole: {dipole_traj_path}")
    baseline_dipoles = np.load(dipole_traj_path) # [N, 3]

    print(f"[*] Loading MD trajectory: {traj_path}")
    traj = ase.io.read(traj_path, index=':')

    traj = traj[::2]

    if len(traj) != len(baseline_dipoles):
        print(f"[!] Warning: stride=2 length mismatch ({len(traj)}) vs baseline ({len(baseline_dipoles)})")
        print(f"[!] Truncating to min length...")
        min_len = min(len(traj), len(baseline_dipoles))
        traj = traj[:min_len]
        baseline_dipoles = baseline_dipoles[:min_len]

    dataset = []
    print("Status update.")
    for idx, atoms in tqdm(enumerate(traj), total=len(traj), desc="Processing"):
        z = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)
        pos = torch.tensor(atoms.get_positions(), dtype=torch.float32) * 1.889726125

        edge_index = build_edge_index(pos, r_cut)
        data = Data(x=pos, z=z, edge_index=edge_index)
        dataset.append(data)

    batch_size = 256
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model = SmallPaiNN(in_channels=32, num_layers=3, rbf_dim=8, r_cut=r_cut).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"[*] Running inference (Delta)")
    delta_predictions = []
    with torch.no_grad():
        for data in tqdm(loader, desc="Processing"):
            z = data.z.to(device)
            pos = data.x.to(device)
            edge_index = data.edge_index.to(device)
            batch = data.batch.to(device)

            pred_delta, _ = model(z, pos, edge_index, batch) # [batch_size, 3] Debye
            delta_predictions.append(pred_delta.cpu().numpy())

    delta_dipoles_all = np.concatenate(delta_predictions, axis=0)

    print(f"[*] Correcting: Target = Baseline(DeepHartree) + Delta_Correction(SmallPaiNN)")
    corrected_dipoles = baseline_dipoles + delta_dipoles_all
    np.save(out_path, corrected_dipoles)

    original_mean_norm = np.linalg.norm(baseline_dipoles, axis=1).mean()
    corrected_mean_norm = np.linalg.norm(corrected_dipoles, axis=1).mean()
    delta_mean_norm = np.linalg.norm(delta_dipoles_all, axis=1).mean()

    print(f"\n[+] Delta correction complete: {out_path}")
    print(f"  - Original Mean Norm: {original_mean_norm:.4f} Debye")
    print(f"  - SmallPaiNN Delta Mean Norm: {delta_mean_norm:.4f} Debye")
    print(f"  - Corrected Mean Norm: {corrected_mean_norm:.4f} Debye")

if __name__ == "__main__":
    main()
