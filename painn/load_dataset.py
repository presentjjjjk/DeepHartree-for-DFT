import numpy as np
import os
from torch.utils.data import Dataset
import json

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

class StreamingMoleculeDataset(Dataset):
    """Streaming molecule dataset - loads data on demand"""
    def __init__(self, cub_files, transform=None):
        self.cub_files = cub_files
        self.transform = transform
    
    def __len__(self):
        return len(self.cub_files)
    
    def __getitem__(self, idx):
        # Parse single file on demand
        file_path = self.cub_files[idx]
        atom_charges, atom_coords, grid_coords, density_grid = parse_cub_file(file_path)
                
        molecule = {
            'charges': atom_charges,
            'coords': atom_coords,
            'grid_coords': grid_coords,
            'density_grids': density_grid
        }
        
        if self.transform:
            molecule = self.transform(molecule)
            
        return molecule

def load_data_split(data_split_path):
    """Load dataset split from JSON file"""
    if not os.path.exists(data_split_path):
        raise FileNotFoundError(f"Data split file not found: {data_split_path}")
    
    print(f"Loading data split from: {data_split_path}")
    with open(data_split_path, 'r', encoding='utf-8') as f:
        data_split = json.load(f)
    
    return data_split