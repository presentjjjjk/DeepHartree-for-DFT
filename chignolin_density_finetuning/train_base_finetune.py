import sys
import os
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from scipy.spatial import cKDTree
import copy
import random

# ==========================================
# Dynamically import existing network architecture and scheduler from painn library
# ==========================================
_painn_dir = r"../painn"
if _painn_dir not in sys.path:
    sys.path.insert(0, _painn_dir)

from painn import DeepHartree
from torch.optim.lr_scheduler import CosineAnnealingLR

import importlib.util
_spec = importlib.util.spec_from_file_location("painn_train_module", os.path.join(_painn_dir, "train.py"))
_painn_train = importlib.util.module_from_spec(_spec)
sys.modules["painn_train_module"] = _painn_train
_spec.loader.exec_module(_painn_train)

build_edge_index = _painn_train.build_edge_index
build_grid_edge_index = _painn_train.build_grid_edge_index
load_erf_parameters = _painn_train.load_erf_parameters

class InMemoryDensityDataset(Dataset):
    """
    Since the dataset has only 100 samples, load all .npz data into memory for extreme IO speed.
    """
    def __init__(self, npz_files):
        self.data_list = []
        for f in npz_files:
            try:
                data = np.load(f)
                self.data_list.append({
                    'charges': data['z'],
                    # Forcibly revert upstream generated Angstrom coordinates to Bohr radius to ensure atomic units!
                    'coords': data['pos'] / 0.529177,
                    'grid_coords': data['grid_coords'],
                    'grid_weights': data['grid_weights'],
                    'density_grids': data['grid_rho']
                })
            except Exception as e:
                print(f"Error loading {f}: {e}")
        
    def __len__(self):
        return len(self.data_list)
        
    def __getitem__(self, idx):
        return self.data_list[idx]

def collate_fn(batch):
    return batch

def collate_graphs(batch, input_channels, device, r_cut=8.0, r_cut_grid=8.0, is_training=True, eval_seed=42):
    xs, hs, grid_cs, dens, weights = [], [], [], [], []
    edge_indices, grid_edge_indices = [], []
    node_batches, grid_batches = [], []
    node_offset, grid_offset = 0, 0

    torch_gen = None if is_training else torch.Generator(device=device).manual_seed(eval_seed)

    for gi, m in enumerate(batch):
        charges = torch.tensor(m['charges'], dtype=torch.float32, device=device)
        x_i = torch.tensor(m['coords'], dtype=torch.float32, device=device)
        num_atoms = charges.shape[0]

        grid_coords_full = torch.tensor(m['grid_coords'], dtype=torch.float32, device=device)
        num_grid = grid_coords_full.shape[0]
        
        num_samples = min(1000, num_grid) if is_training else num_grid
        
        sampled_indices = torch.randperm(num_grid, generator=torch_gen, device=device)[:num_samples]
        
        grid_i = grid_coords_full[sampled_indices].clone().detach().requires_grad_(True)
        # Support conversion for indexing original ndarray or list
        dens_raw = m['density_grids'] if isinstance(m['density_grids'], np.ndarray) else np.array(m['density_grids'])
        dens_i = torch.tensor(dens_raw[sampled_indices.cpu().numpy()], dtype=torch.float32, device=device)
        
        weights_raw = m['grid_weights'] if isinstance(m['grid_weights'], np.ndarray) else np.array(m['grid_weights'])
        weights_i = torch.tensor(weights_raw[sampled_indices.cpu().numpy()], dtype=torch.float32, device=device)

        # Build initial distribution of atomic features (100 -> input_channels)
        h_i = charges.unsqueeze(1)

        ei = build_edge_index(x_i, r_cut)
        gei = build_grid_edge_index(grid_i, x_i, r_cut_grid)
        edge_indices.append(ei + node_offset)
        gei_offset = torch.stack([gei[0] + grid_offset, gei[1] + node_offset], dim=0)
        grid_edge_indices.append(gei_offset)

        xs.append(x_i)
        hs.append(h_i)
        grid_cs.append(grid_i)
        dens.append(dens_i)
        weights.append(weights_i)
        node_batches.append(torch.full((num_atoms,), gi, dtype=torch.long, device=device))
        grid_batches.append(torch.full((grid_i.shape[0],), gi, dtype=torch.long, device=device))
        node_offset += num_atoms
        grid_offset += grid_i.shape[0]

    return {
        'x': torch.cat(xs, dim=0), 
        'h': torch.cat(hs, dim=0), 
        'grid_coords': torch.cat(grid_cs, dim=0), 
        'density_grids': torch.cat(dens, dim=0),
        'grid_weights': torch.cat(weights, dim=0),
        'edge_index': torch.cat(edge_indices, dim=1), 
        'grid_edge_index': torch.cat(grid_edge_indices, dim=1),
        'node_batch': torch.cat(node_batches, dim=0), 
        'grid_batch': torch.cat(grid_batches, dim=0),
    }

def compute_laplacian_batch(model, batch, is_training=True):
    """
    Get negative Laplacian of potential divided by 4*pi to recover electron density rho
    """
    output = model(
        batch['h'], batch['x'], batch['edge_index'],
        batch['grid_coords'], batch['grid_edge_index'],
        batch['node_batch'], batch['grid_batch']
    ).squeeze(-1)
    
    first_derivatives = torch.autograd.grad(
        outputs=output,
        inputs=batch['grid_coords'],
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True,
        allow_unused=True
    )[0]
    if first_derivatives is None:
        first_derivatives = torch.zeros_like(batch['grid_coords'])

    laplacian = torch.zeros_like(output)
    for i in range(3):
        second = torch.autograd.grad(
            outputs=first_derivatives[:, i],
            inputs=batch['grid_coords'],
            grad_outputs=torch.ones_like(first_derivatives[:, i]),
            create_graph=is_training,
            retain_graph=True if is_training else (i<2),
            allow_unused=True
        )[0]
        second_i = torch.zeros_like(output) if second is None else second[:, i]
        laplacian += second_i
    return laplacian

def evaluate_with_batches(eval_loader, model, device, input_channels):
    model.eval()

    num_abs_err = 0.0
    num_sq_err = 0.0
    total_weight = 0.0
    total_abs_dens_weight = 0.0
    total_batches = 0
    micro_batch_size = 10000
    eps = 1e-12

    try:
        pbar = tqdm(eval_loader, desc="Evaluating Test Set", unit="mol")
        for molecules in pbar:
            if len(molecules) == 0:
                continue
            mol = molecules[0]
            grid_coords_full = mol['grid_coords']
            grid_weights_full = np.array(mol['grid_weights'])
            density_full = np.array(mol['density_grids'])
            G = len(grid_coords_full)

            mol_abs_err = 0.0
            mol_sq_err = 0.0
            mol_weight = 0.0
            # Number of electrons = sum of nuclear charges (sum of atomic numbers equals total electrons for neutral molecules)
            mol_n_elec = float(np.sum(mol['charges']))

            # Sequential inference of grids in small chunks
            for start in range(0, G, micro_batch_size):
                end = min(start + micro_batch_size, G)
                chunk_mol = {
                    'charges': mol['charges'],
                    'coords': mol['coords'],
                    'grid_coords': grid_coords_full[start:end],
                    'grid_weights': grid_weights_full[start:end],
                    'density_grids': density_full[start:end]
                }
                batch = collate_graphs([chunk_mol], input_channels, device, is_training=False)
                pred = compute_laplacian_batch(model, batch, is_training=False) / (-4 * torch.pi)
                dens = batch['density_grids']
                weights = batch['grid_weights']

                diff = dens - pred
                
                # Guard against NaN in predictions
                valid_mask = torch.isfinite(pred) & torch.isfinite(dens)
                if not valid_mask.any():
                    continue
                diff = dens - pred
                diff = torch.where(valid_mask, diff, torch.zeros_like(diff))
                
                mol_abs_err += torch.sum(torch.abs(diff) * weights).item()
                mol_sq_err += torch.sum((diff * diff) * weights).item()
                mol_weight += torch.sum(weights).item()

                del batch, pred, dens, diff

            num_abs_err += mol_abs_err
            num_sq_err += mol_sq_err
            total_weight += mol_weight
            total_abs_dens_weight += mol_n_elec
            total_batches += 1

            pbar.set_postfix(
                nmae=f"{(num_abs_err/max(total_abs_dens_weight, eps)):.6f}",
                mae=f"{(num_abs_err/max(total_weight, eps)):.6f}",
                rmse=f"{((num_sq_err/max(total_weight, eps))**0.5):.6f}"
            )

        if total_weight == 0:
            return float('inf'), float('inf'), float('inf'), 0

        # Compute average metrics
        nmae = num_abs_err / max(total_abs_dens_weight, eps)
        mae = num_abs_err / max(total_weight, eps)
        rmse = (num_sq_err / max(total_weight, eps)) ** 0.5
        
        return nmae, mae, rmse, total_batches
    finally:
        pass


def train():
    max_steps = 100000
    learning_rate = 3e-4
    eval_interval = 5000
    checkpoint_interval = 5000
    warmup_steps = 3000
    patience = 5
    
    dataset_dir = "data"
    save_dir = "finetune_base_results"
    os.makedirs(save_dir, exist_ok=True)

    npz_files = glob.glob(os.path.join(dataset_dir, "*.npz"))
    if len(npz_files) == 0:
        raise FileNotFoundError(f"Could not find any .npz files in {dataset_dir}.")
        
    print(f"Found {len(npz_files)} NPZ samples, preparing memory loading...")

    # Load all into memory and fixed dataset slice
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
    np.random.shuffle(npz_files)
    train_files = npz_files[:80]
    val_files = npz_files[80:85]
    test_files = npz_files[85:]
    
    print(f"Loading into memory: (Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)})...")
    train_dataset = InMemoryDensityDataset(train_files)
    val_dataset = InMemoryDensityDataset(val_files)
    test_dataset = InMemoryDensityDataset(test_files)

    # Random iteration engine
    def infinite_dataloader(dataset, batch_size=4, seed=42):
        rng = np.random.RandomState(seed)
        n = len(dataset)
        while True:
            indices = rng.choice(n, batch_size, replace=True)
            yield [dataset[i] for i in indices]

    train_iter = infinite_dataloader(train_dataset)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining Device: {device}")

    # Configure model feature channels
    input_channels = 32
    channels_config = [
        (input_channels, 40),
        (40, 48),
        (48, 48),
    ]

    param = load_erf_parameters()
    # Base model
    model = DeepHartree(channels_config, param).to(device)
    
    # For fine-tuning, load weights of base task
    pretrained_path = r"../energy_barrier/best_model.pth"
    if os.path.exists(pretrained_path):
        print(f"Loading pretrained base weights (DeepHartree): {pretrained_path}")
        ckpt = torch.load(pretrained_path, map_location=device, weights_only=False)
        state = ckpt.get('model_state_dict', ckpt) 
        model.load_state_dict(state, strict=False)
    
    # Ensure parameters are trainable
    for p in model.parameters():
        p.requires_grad = True
    print("Model parameters are set to trainable (Fine-tuning Base Model).")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,d}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = CosineAnnealingLR(optimizer, T_max=max_steps - warmup_steps, eta_min=1e-7)

    best_val_loss = float('inf')
    best_state = None
    step = 0
    epochs_no_improve = 0

    pbar = tqdm(total=max_steps, desc="Steps")
    train_history, val_history = [], []

    while step < max_steps:
        # Sample one molecule per step
        molecules = next(train_iter)
        model.train()
        
        batch = collate_graphs(molecules, input_channels, device, is_training=True)

        optimizer.zero_grad()
        pred = compute_laplacian_batch(model, batch, is_training=True) / (-4 * torch.pi)
        
        # MAE Loss
        loss = torch.sum(torch.abs(pred - batch['density_grids']) * batch['grid_weights']) / torch.sum(batch['grid_weights'])
        
        loss.backward()
        
        # Skip NaN/Inf loss to prevent corrupting model weights
        if not torch.isfinite(loss):
            print(f"\n[Warning] Step {step}: loss is {loss.item():.6f}, skipping parameter update.")
            optimizer.zero_grad()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        # Learning rate Warmup logic
        if step < warmup_steps:
            current_lr = learning_rate * (step + 1) / warmup_steps
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
        else:
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']

        step += 1
        pbar.update(1)
        pbar.set_postfix({'w-loss': f'{loss.item():.6f}', 'lr': f'{current_lr:.6f}'})

        train_history.append({'step': step, 'loss': float(loss.item())})
        del batch, pred, loss
        
        # Val evaluation
        if step % eval_interval == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
            val_nmae, val_mae, val_rmse, num_batches = evaluate_with_batches(val_loader, model, device, input_channels)
            val_history.append({'step': step, 'val_nmae': float(val_nmae), 'val_mae': val_mae, 'val_rmse': val_rmse})
            
            if val_nmae < best_val_loss:
                best_val_loss = val_nmae
                epochs_no_improve = 0
                best_state = copy.deepcopy(model.state_dict())
                torch.save(best_state, os.path.join(save_dir, 'best_model.pth'))
                print(f"\n*** New best val NMAE: {best_val_loss:.6f}, updated optimal weights ***")
            else:
                epochs_no_improve += 1
                print(f"\n    [EarlyStopping] No improvement on validation set ({epochs_no_improve}/{patience})")
                if epochs_no_improve >= patience:
                    print(f"\n*** Early stopping triggered, ending training! ***")
                    break

        if step % checkpoint_interval == 0:
            ckpt = {
                'step': step,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_history': train_history,
                'val_history': val_history,
                'best_val_loss': best_val_loss
            }
            torch.save(ckpt, os.path.join(save_dir, f'checkpoint_step_{step}.pth'))

    pbar.close()
    
    # Restore best weights for testing
    if best_state is not None:
        # Verify no NaN in best weights
        has_nan = any(torch.isnan(v).any() for v in best_state.values())
        if has_nan:
            print("[Warning] best_state contains NaN weights, skipping final test!")
        else:
            model.load_state_dict(best_state)
            print("\n==================================")
            print("Best weights restored, starting final test...")
            print("==================================")
            test_nmae, test_mae, test_rmse, _ = evaluate_with_batches(test_loader, model, device, input_channels)
            print(f"==> Final Test-Set Results | Weighted NMAE: {test_nmae:.6f}, MAE: {test_mae:.6f}, RMSE: {test_rmse:.6f}")
            print("Direct fine-tuning task completed.")

if __name__ == '__main__':
    train()
