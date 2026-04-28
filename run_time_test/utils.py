import numpy as np
import torch
import os
import json
from glob import glob
from scipy.spatial import cKDTree

def parse_cub_file(file_path):
    """
    Parse a single .cub file.
    Returns: atom_charge, atom_coords, grid_coords, density_grid
    """
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    # Skip first two comment lines
    line_idx = 2
    
    # Line 3: number of atoms and origin coordinates
    parts = lines[line_idx].split()
    n_atoms = int(parts[0])
    origin = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
    line_idx += 1
    
    # Lines 4-6: grid info
    grid_info = []
    for i in range(3):
        parts = lines[line_idx].split()
        n_points = int(parts[0])
        vector = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
        grid_info.append((n_points, vector))
        line_idx += 1
    
    # Parse atom info
    atom_charges = []
    atom_coords = []
    
    for i in range(n_atoms):
        parts = lines[line_idx].split()
        atomic_number = int(parts[0])
        x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
        
        atom_charges.append(atomic_number)  
        atom_coords.append([x, y, z])
        line_idx += 1
    
    atom_charges = np.array(atom_charges)
    atom_coords = np.array(atom_coords)
    
    # Generate grid coordinates
    nx, vx = grid_info[0]
    ny, vy = grid_info[1] 
    nz, vz = grid_info[2]

    i_indices, j_indices, k_indices = np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij'
    )
    
    # Vectorized computation of all grid coordinates
    grid_coords = (
        origin[np.newaxis, :] + 
        i_indices.flatten()[:, np.newaxis] * vx[np.newaxis, :] +
        j_indices.flatten()[:, np.newaxis] * vy[np.newaxis, :] +
        k_indices.flatten()[:, np.newaxis] * vz[np.newaxis, :]
    )
    
    # Batch parse density data
    density_text = ''.join(lines[line_idx:])
    density_grid = np.fromstring(density_text, sep=' ')
    
    return atom_charges, atom_coords, grid_coords, density_grid


def build_edge_index(x, r_cut):
    x_np = x.detach().cpu().numpy()
    tree = cKDTree(x_np)
    pairs = np.array(list(tree.query_pairs(r_cut)), dtype=np.int64)  # [E,2] with i<j
    if pairs.size == 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)
    # Make directed edges (i->j, j->i)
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


def load_erf_parameters():
    base_dir = './core_density_fitting/'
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