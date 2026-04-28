import numpy as np
import torch
import torch.nn as nn
from load_dataset import StreamingMoleculeDataset
import random
from sklearn.model_selection import train_test_split
from painn import DeepHartree
from tqdm import tqdm
from torch.utils.data import DataLoader
from scipy.spatial import cKDTree
from sklearn.metrics import r2_score
import os
from glob import glob
import json
import copy
from scheduler import PowerDecayScheduler

def load_erf_parameters():
    base_dir = os.path.join(os.path.dirname(__file__), 'core_density_fitting')
    files = glob(os.path.join(base_dir, '*.json'))
    sym2Z = {
        'H':1,'C':6,'N':7,'O':8,'F':9
    }
    params = {}
    for f in files:
        try:
            with open(f, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
            name = os.path.splitext(os.path.basename(f))[0]
            parts = name.split('_')
            sym = parts[-1]
            z = sym2Z.get(sym)
            if z is None:
                continue
            if 'Q' in data and 'sigma' in data:
                params[z] = {'Q': data['Q'], 'sigma': data['sigma']}
        except Exception:
            pass
    return params

def collate_fn(batch):
    return batch

def prepare_streaming_data(dataset_dir, val_size=1000, test_size=0.1, random_state=42, batch_size=64):

    cub_files = glob(os.path.join(dataset_dir, "*.cub"))
    random.seed(random_state)
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    train_val_files, test_files = train_test_split(
        cub_files, test_size=test_size, random_state=random_state, shuffle=True
    )
    val_files = random.sample(train_val_files, val_size)
    train_files = [f for f in train_val_files if f not in val_files]
    print(f"Train files: {len(train_files)}")
    print(f"Val files: {len(val_files)}")
    print(f"Test files: {len(test_files)}")
    data_split = {
        'train_files': train_files,
        'val_files': val_files,
        'test_files': test_files,
        'random_state': random_state,
        'val_size': val_size,
        'test_size': test_size
    }
    train_dataset = StreamingMoleculeDataset(train_files)
    val_dataset = StreamingMoleculeDataset(val_files)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=16, pin_memory=True,persistent_workers=True, prefetch_factor=4)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    return train_loader, val_loader, data_split


def build_edge_index(x, r_cut):
    x_np = x.detach().cpu().numpy()
    tree = cKDTree(x_np)
    pairs = np.array(list(tree.query_pairs(r_cut)), dtype=np.int64)  # [E,2] with i<j
    if pairs.size == 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)
    # Convert to directed edges (i->j, j->i)
    ij = torch.from_numpy(pairs).to(x.device)
    edge_index = torch.cat([ij.t(), ij[:, [1, 0]].t()], dim=1).contiguous()
    return edge_index.long()

def build_grid_edge_index(grid_coords, x, r_cut_grid):
    x_np = x.detach().cpu().numpy()
    g_np = grid_coords.detach().cpu().numpy()
    tree = cKDTree(x_np)

    neigh = tree.query_ball_point(g_np, r_cut_grid)  # list[list[int]], len=G
    if len(neigh) == 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)

    lens = np.fromiter((len(ns) for ns in neigh), dtype=np.int64)
    if lens.sum() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)

    grid_idx = np.repeat(np.arange(len(neigh), dtype=np.int64), lens)
    node_idx = np.concatenate(neigh).astype(np.int64, copy=False)

    grid_idx = torch.from_numpy(grid_idx).to(x.device)
    node_idx = torch.from_numpy(node_idx).to(x.device)
    return torch.stack([grid_idx, node_idx], dim=0).contiguous()

def collate_graphs(batch, input_channels, device, r_cut=8.0, r_cut_grid=8.0, is_training=True, eval_seed=42):
    xs, hs, grid_cs, dens = [], [], [], []
    edge_indices, grid_edge_indices = [], []
    node_batches, grid_batches = [], []
    node_offset, grid_offset = 0, 0

    # Use fixed generator for reproducibility during evaluation
    torch_gen = None if is_training else torch.Generator(device=device).manual_seed(eval_seed)

    for gi, m in enumerate(batch):
        charges = torch.tensor(m['charges'], dtype=torch.float32, device=device)
        x_i = torch.tensor(m['coords'], dtype=torch.float32, device=device)
        num_atoms = charges.shape[0]

        grid_coords_full = torch.tensor(m['grid_coords'], dtype=torch.float32, device=device)
        num_grid = grid_coords_full.shape[0]
        num_samples = min(100, num_grid) if is_training else num_grid
        sampled_indices = torch.randperm(num_grid, generator=torch_gen, device=device)[:num_samples]
        grid_i = grid_coords_full[sampled_indices].clone().detach().requires_grad_(True)
        dens_i = torch.tensor(m['density_grids'][sampled_indices.cpu().numpy()], dtype=torch.float32, device=device)

        # Build node features h
        h_0e = charges.unsqueeze(1)
        h_0o = torch.zeros(num_atoms, input_channels, dtype=torch.float32, device=device)
        h_high = []
        for l in range(1,5):
            h_high.append(torch.zeros(num_atoms, (2*l+1) * (input_channels//(2*l+1)), dtype=torch.float32, device=device))
            h_high.append(torch.zeros(num_atoms, (2*l+1) * (input_channels//(2*l+1)), dtype=torch.float32, device=device))
        
        h_i = torch.cat([h_0e, h_0o] + h_high, dim=-1)

        ei = build_edge_index(x_i, r_cut)
        gei = build_grid_edge_index(grid_i, x_i, r_cut_grid)
        edge_indices.append(ei + node_offset)
        gei_offset = torch.stack([gei[0] + grid_offset, gei[1] + node_offset], dim=0)
        grid_edge_indices.append(gei_offset)

        xs.append(x_i); hs.append(h_i); grid_cs.append(grid_i); dens.append(dens_i)
        node_batches.append(torch.full((num_atoms,), gi, dtype=torch.long, device=device))
        grid_batches.append(torch.full((grid_i.shape[0],), gi, dtype=torch.long, device=device))
        node_offset += num_atoms
        grid_offset += grid_i.shape[0]

    x = torch.cat(xs, dim=0)
    h = torch.cat(hs, dim=0)
    grid_coords = torch.cat(grid_cs, dim=0)
    density_grids = torch.cat(dens, dim=0)
    edge_index = torch.cat(edge_indices, dim=1)
    grid_edge_index = torch.cat(grid_edge_indices, dim=1)
    node_batch = torch.cat(node_batches, dim=0)
    grid_batch = torch.cat(grid_batches, dim=0)

    return {
        'x': x, 'h': h, 'grid_coords': grid_coords, 'density_grids': density_grids,
        'edge_index': edge_index, 'grid_edge_index': grid_edge_index,
        'node_batch': node_batch, 'grid_batch': grid_batch,
    }

# Compute Laplacian over batched graphs
def compute_laplacian_batch(model, batch ,is_training=True):
    output = model(
        batch['h'], batch['x'], batch['edge_index'],
        batch['grid_coords'], batch['grid_edge_index'],
        batch['node_batch'], batch['grid_batch']
    )
    output = output.squeeze(-1)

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
    prev_flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    total_loss = 0.0
    total_mae = 0.0
    total_rmse = 0.0
    total_batches = 0
    micro_batch_size = 5000
    eps = 1e-12

    try:
        pbar = tqdm(eval_loader, desc="Evaluating", unit="mol")
        for molecules in pbar:
            if len(molecules) == 0:
                continue
            mol = molecules[0]
            grid_coords_full = mol['grid_coords']
            density_full = mol['density_grids']
            G = len(grid_coords_full)

            num_abs = 0.0
            denom = 0.0
            sse = 0.0
            count = 0

            for start in range(0, G, micro_batch_size):
                end = min(start + micro_batch_size, G)
                chunk_mol = {
                    'charges': mol['charges'],
                    'coords': mol['coords'],
                    'grid_coords': grid_coords_full[start:end],
                    'density_grids': density_full[start:end],
                }
                batch = collate_graphs([chunk_mol], input_channels, device, is_training=False)
                pred = compute_laplacian_batch(model, batch, is_training=False) / (-4 * torch.pi)
                dens = batch['density_grids']

                diff = dens - pred
                num_abs += torch.sum(torch.abs(diff)).item()
                denom += torch.sum(dens).item()
                sse += torch.sum(diff * diff).item()
                count += dens.numel()

                del batch, pred, dens, diff

            loss = num_abs / max(denom, eps)
            mae = num_abs / max(count, 1)
            rmse = (sse / max(count, 1)) ** 0.5

            total_loss += float(loss)
            total_mae += float(mae)
            total_rmse += float(rmse)
            total_batches += 1

            pbar.set_postfix(
                loss=f"{total_loss/total_batches:.6f}",
                mae=f"{total_mae/total_batches:.6f}",
                rmse=f"{total_rmse/total_batches:.6f}",
            )

        if total_batches == 0:
            return float('inf'), float('inf'), float('inf'), 0

        loss = total_loss / total_batches
        mae = total_mae / total_batches
        rmse = total_rmse / total_batches
        print(f"loss: {loss:.6f}, mae: {mae:.6f}, rmse: {rmse:.6f}")
        return loss, mae, rmse, total_batches
    finally:
        for p, r in zip(model.parameters(), prev_flags):
            p.requires_grad_(r)


def save_checkpoint(save_dir, step, model, optimizer, scheduler, train_history, val_history, best_state, best_val_loss, channels_config):
    ckpt = {
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'train_history': train_history,
        'val_history': val_history,
        'best_model_state_dict': best_state,
        'best_val_loss': best_val_loss,
        'channels_config': channels_config,
    }
    step_path = os.path.join(save_dir, f'checkpoint_step_{step}.pth')
    torch.save(ckpt, step_path)

def train(max_steps=50000, batch_size=64, learning_rate=1e-3, val_size=10, val_interval=100, checkpoint_interval=100):
    
    dataset_dir = '/fastdataset/qm9_rho_PBE'
    save_dir = "training_results"
    os.makedirs(save_dir, exist_ok=True)
    data_split_path = os.path.join(save_dir, 'data_split.json')

    train_loader, val_loader, data_split = prepare_streaming_data(
        dataset_dir, val_size=val_size, test_size=0.1, random_state=42, batch_size=batch_size
    )
    with open(data_split_path, 'w', encoding='utf-8') as f:
        json.dump(data_split, f, ensure_ascii=False, indent=2)
    print(f"Data split saved to: {data_split_path}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_history = []
    val_history = []
    best_val_loss = float('inf')
    best_state = None
    step = 0

    input_channels = 32
    channels_config = [
        (input_channels, 40),
        (40, 48),
        (48, 48),
    ]

    param = load_erf_parameters()
    model = DeepHartree(channels_config, param).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = PowerDecayScheduler(optimizer=optimizer)
    criterion = nn.L1Loss()

    def infinite_dataloader(dataloader):
        while True:
            for batch in dataloader:
                yield batch

    train_iter = infinite_dataloader(train_loader)
    pbar = tqdm(total=max_steps, desc="Training", initial=step)

    while step < max_steps:
        molecules = next(train_iter)
        model.train()
        batch = collate_graphs(molecules, input_channels, device, is_training=True)

        optimizer.zero_grad()
        pred = compute_laplacian_batch(model, batch, is_training=True) / (-4 * torch.pi)
        loss = criterion(pred, batch['density_grids'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        r2 = r2_score(batch['density_grids'].detach().cpu().numpy(), pred.detach().cpu().numpy())
        step += 1
        pbar.update(1)
        current_lr = scheduler.get_last_lr()[0]
        pbar.set_postfix({'loss': f'{loss.item():.6f}', 'r2': f'{r2:.4f}', 'lr': f'{current_lr:.6f}'})

        train_history.append({'step': step, 'loss': float(loss.item())})
        
        del batch, pred, loss
        # Validation and best model update
        if step % val_interval == 0 :
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            val_loss, val_mae, val_rmse, num_batches = evaluate_with_batches(val_loader, model, device, input_channels)
            val_history.append({'step': step, 'val_loss': float(val_loss), 'val_mae': float(val_mae), 'val_rmse': float(val_rmse), 'num_batches': int(num_batches)})
            if num_batches > 0 and val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                torch.save(best_state, os.path.join(save_dir, 'best_model.pth'))
                print(f"*** New best val loss: {best_val_loss:.6f}, model saved ***")

        # Save checkpoint every checkpoint_interval steps
        if step % checkpoint_interval == 0:
            save_checkpoint(
                save_dir=save_dir,
                step=step,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                train_history=train_history,
                val_history=val_history,
                best_state=best_state,
                best_val_loss=best_val_loss,
                channels_config=channels_config
            )
            print(f"Checkpoint Saved (step={step})")

    pbar.close()

    if best_state is not None:
        model.load_state_dict(best_state)
        print("Best model weights restored.")
        test_loss, test_mae, test_rmse, _ = evaluate_with_batches(DataLoader(StreamingMoleculeDataset(data_split['test_files']), batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True), model, device, input_channels)
        print(f"Test loss: {test_loss:.6f}, MAE: {test_mae:.6f}, RMSE: {test_rmse:.6f}")

if __name__ == '__main__':
    train(max_steps=1e6, batch_size=16, learning_rate=1e-3, val_size=100, val_interval=5000,checkpoint_interval=5000)
        

        
