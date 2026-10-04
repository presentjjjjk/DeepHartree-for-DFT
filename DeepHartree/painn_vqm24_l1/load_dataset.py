import os
from glob import glob

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


R_CUT_BOHR = 9.448630623  # 5 Angstrom



def _decode_text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _build_atom_edges(coords_bohr, r_cut=R_CUT_BOHR):
    displacement = coords_bohr[:, None, :] - coords_bohr[None, :, :]
    distance_sq = np.sum(displacement * displacement, axis=-1)
    pairs = np.argwhere(np.triu(distance_sq < r_cut * r_cut, k=1)).astype(
        np.int64, copy=False
    )
    if pairs.size == 0:
        return np.empty((2, 0), dtype=np.int64)
    return np.concatenate((pairs, pairs[:, [1, 0]]), axis=0).T


def load_all_molecules(dataset_dir, max_mol=None):
    """Load VQM24 HDF5 metadata and density matrices and pre-build PySCF molecules."""
    import h5py
    from pyscf import gto

    h5_files = sorted(glob(os.path.join(dataset_dir, "shards", "*.h5")))
    if not h5_files:
        h5_files = sorted(glob(os.path.join(dataset_dir, "*.h5")))
    if not h5_files:
        raise FileNotFoundError(f"No HDF5 shards found under {dataset_dir}")

    total_mols = 0
    for h5_file in h5_files:
        with h5py.File(h5_file, "r") as handle:
            if "molecules" in handle:
                total_mols += len(handle["molecules"])
    if max_mol is not None:
        total_mols = min(total_mols, max_mol)

    print(f"Scanning and loading H5 shards from: {dataset_dir}")
    print(f"Found {total_mols} molecules. Pre-constructing PySCF molecules...")

    molecules = []
    with tqdm(total=total_mols, desc="Loading and building PySCF mol objects") as pbar:
        for h5_file in h5_files:
            if max_mol is not None and len(molecules) >= max_mol:
                break
            with h5py.File(h5_file, "r") as handle:
                if "molecules" not in handle:
                    continue
                for mol_id in sorted(handle["molecules"]):
                    if max_mol is not None and len(molecules) >= max_mol:
                        break

                    group = handle["molecules"][mol_id]
                    coords_angstrom = group["coords"][:]
                    symbols = [_decode_text(symbol) for symbol in group["symbols"][:]]
                    basis = _decode_text(group.attrs.get("basis", "def2-svp"))
                    charge = int(group.attrs.get("charge", 0))
                    spin = int(group.attrs.get("spin", 0))
                    if charge != 0 or spin != 0:
                        raise ValueError(
                            f"VQM24 record {mol_id} must be neutral and closed-shell; "
                            f"got charge={charge}, spin={spin}"
                        )

                    atom = "\n".join(
                        f"{symbol} {coord[0]} {coord[1]} {coord[2]}"
                        for symbol, coord in zip(symbols, coords_angstrom)
                    )
                    mol = gto.M(
                        atom=atom,
                        basis=basis,
                        charge=charge,
                        spin=spin,
                        unit="Angstrom",
                        verbose=0,
                    )

                    dm_data = {}
                    if "dm_triu" in group:
                        dm_data["dm_triu"] = group["dm_triu"][:]
                        dm_data["dm_shape"] = tuple(group.attrs["dm_shape"])
                    elif "dm" in group:
                        dm_data["dm"] = group["dm"][:]
                    else:
                        raise KeyError(f"{h5_file}::{mol_id} has no dm or dm_triu dataset")

                    molecules.append(
                        {
                            "dataset_id": f"{os.path.basename(h5_file)}::{mol_id}",
                            "symbols": symbols,
                            "coords": coords_angstrom,
                            **dm_data,
                            "charge": charge,
                            "spin": spin,
                            "basis": basis,
                            "mol": mol,
                            "edge_index": _build_atom_edges(mol.atom_coords()),
                        }
                    )
                    pbar.update(1)

    print(f"Successfully loaded {len(molecules)} molecules in total.")
    return molecules


class MemoryDensityMatrixDataset(Dataset):
    """Evaluate electron density from stored density matrices on PySCF grids."""

    def __init__(self, molecules, is_training=True, transform=None):
        self.molecules = molecules
        self.is_training = is_training
        self.transform = transform

    def __len__(self):
        return len(self.molecules)

    @staticmethod
    def _restore_density_matrix(item):
        if "dm_triu" not in item:
            return item["dm"]

        nao = int(item["dm_shape"][0])
        triangle = np.triu_indices(nao)
        dm = np.zeros((nao, nao), dtype=item["dm_triu"].dtype)
        dm[triangle] = item["dm_triu"]
        return dm + dm.T - np.diag(np.diag(dm))

    def __getitem__(self, idx):
        from pyscf import dft

        item = self.molecules[idx]
        mol = item["mol"]
        dm = self._restore_density_matrix(item)

        grids = dft.gen_grid.Grids(mol)
        grids.level = 0
        grids.build()
        full_coords = grids.coords
        full_weights = grids.weights

        num_grid = full_coords.shape[0]
        num_samples = min(100, num_grid) if self.is_training else num_grid
        if self.is_training:
            indices = np.random.choice(
                num_grid, num_samples, replace=False
            )
        else:
            indices = np.arange(num_grid)

        grid_coords = full_coords[indices]
        grid_weights = full_weights[indices]
        ao = dft.numint.eval_ao(mol, grid_coords)
        density = dft.numint.eval_rho(mol, ao, dm)

        molecule = {
            "dataset_id": item["dataset_id"],
            "charges": torch.from_numpy(mol.atom_charges()).to(torch.float32),
            "coords": torch.from_numpy(mol.atom_coords()).to(torch.float32),
            "grid_coords": torch.from_numpy(grid_coords).to(torch.float32),
            "grid_weights": torch.from_numpy(grid_weights).to(torch.float32),
            "density_grids": torch.from_numpy(density).to(torch.float32),
            "edge_index": torch.from_numpy(item["edge_index"]).to(torch.long),
            "full_grid_count": num_grid,
            "sample_count": num_samples,
        }
        return self.transform(molecule) if self.transform else molecule
